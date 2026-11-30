"""Train-split candidate labels for the selector and the residual repair experiment."""
from collections import Counter
import argparse
import json
from pathlib import Path
import random
import numpy as np

from agents.ordered_trials.submission import TrialAgent, features
from agents.distill_d2.data import score_sql
from mp3_sql.common import load_bank, read_jsonl, write_json, write_jsonl
from mp3_sql.environment import Episode, Tools
from sql_repair.controller import model_messages, sql_key, extract_sql

RUN = Path("outputs/ordered-trials")


class Capture:
    def __init__(self):
        self.prompt = None

    def generate(self, task_id, attempt, messages):
        self.prompt = messages
        return ""


def collect():
    rows, manifest, folder = load_bank("train")
    tools = Tools(folder, manifest, cache={})
    records = []
    for row in rows:
        capture = Capture()
        agent = TrialAgent()
        agent.base.load_model = lambda:capture
        episode = Episode(row, tools)
        while episode.submitted is None:
            episode.step(agent.act(episode.observation()))
        checks = [e for e in episode.trace if e["tool"] == "check"]
        hints = next((e["observation"] for e in episode.trace if e["tool"] == "repair_hint"), None)
        if hints is None:
            # Separate training-only probe of all four hints from the original checked draft.
            probe = Episode(row, tools)
            probe.step({"tool":"check","sql":row["issue_sql"]})
            probe.step({"tool":"repair_hint"})
            hints = probe.trace[-1]["observation"]
        candidates = {}
        for sql in [e["sql"] for e in checks] + hints:
            key = sql_key(sql)
            if key and key not in candidates:
                feedback = next((e["observation"] for e in checks if sql == e["sql"]), None)
                if feedback is None:
                    feedback = tools.query(row, sql, True)
                candidates[key] = {"sql":sql, "public":feedback["matches_example"]}
        prompt = capture.prompt
        if prompt is None:
            failed = [e for e in checks if not e["observation"]["matches_example"]]
            if failed:
                prompt = model_messages(episode.observation(),tools.schema(row),failed,None,1)
        records.append({"id":row["id"],"db_id":row["db_id"],"default":episode.submitted,
                        "prompt":prompt, "live_prompt":capture.prompt is not None, "candidates":list(candidates.values())})
    write_jsonl(RUN / "train-pool.jsonl", records)
    for j in range(max(len(r["candidates"]) for r in records)):
        batch = [(row,r["candidates"][j]) for row,r in zip(rows,records) if j < len(r["candidates"])]
        # A public mismatch already fails one of the three instances.
        possible = [(r,c) for r,c in batch if c["public"]]
        passed = score_sql("train",[r for r,c in possible],[c["sql"] for r,c in possible]) if possible else {}
        for r,c in batch:
            c["passed"] = bool(c["public"] and passed.get(r["id"]))
    write_jsonl(RUN / "train-pool.jsonl", records)
    print("Labeled",len(records),"training tasks",flush=True)


def fit():
    records = read_jsonl(RUN / "train-pool.jsonl")
    bank = {r["id"]:r for r in load_bank("train")[0]}
    dbs = sorted({r["db_id"] for r in records})
    random.Random(7506).shuffle(dbs)
    hold = set(dbs[:max(1,len(dbs)//4)])
    differences = []
    examples = []
    for rec in records:
        row = bank[rec["id"]]
        candidates = [c for c in rec["candidates"] if c["public"]]
        if not candidates:
            continue
        for c in candidates:
            c["f"] = np.array(features(c["sql"], row["question"], row["example"]["columns"]))
        default = next((c for c in candidates if sql_key(c["sql"])==sql_key(rec["default"])),candidates[0])
        pairs = [a["f"]-b["f"] for a in candidates for b in candidates if a["passed"] and not b["passed"]]
        if pairs and rec["db_id"] not in hold:
            differences.extend((d,1/len(pairs)) for d in pairs)
        examples.append((rec["db_id"],candidates,default,len(pairs)))
    if not differences:
        raise RuntimeError("No training preference pairs")
    X=np.stack([d for d,w in differences])
    weights=np.array([w for d,w in differences]); weights/=weights.sum()
    beta=np.zeros(X.shape[1])
    for _ in range(600):
        beta += 0.3*(X.T @ (weights/(1+np.exp(np.clip(X @ beta,-40,40)))) - 0.05*beta)
    margin=0.2
    def metrics(held):
        m=Counter()
        for db,cs,default,n in examples:
            if (db in hold)!=held:
                continue
            m["tasks"]+=1
            m["discordant_tasks"]+=int(n>0)
            m["pairs"]+=n
            best=max(cs,key=lambda c:c["f"]@beta)
            chosen=best if (best["f"]-default["f"])@beta>margin else default
            m["gains"]+=int(chosen["passed"] and not default["passed"])
            m["losses"]+=int(not chosen["passed"] and default["passed"])
        return dict(m)
    config={"weights":beta.tolist(),"margin":margin}
    write_json(RUN/"ranker.json",config)
    write_json(RUN/"ranker-fit.json",{"seed":7506,"holdout_databases":sorted(hold),
                                      "train":metrics(False),"holdout":metrics(True)})
    print("Pairwise ranker",metrics(False),metrics(True), flush=True)


def requests():
    records=read_jsonl(RUN/"train-pool.jsonl")
    hard=[r for r in records if not any(c["passed"] for c in r["candidates"])]
    targets=[{"id":r["id"],"messages":r["prompt"]} for r in hard if r["prompt"]]
    write_jsonl(RUN/"hard/requests.jsonl",targets)
    write_json(RUN/"hard/mining.json",{"total":len(records),"uncovered":len(hard),"promptable":len(targets),
                                       "live_prompt":sum(r["live_prompt"] for r in hard)})
    print("Residuals",len(hard),len(targets))


def labels():
    rows,_,folder=load_bank("train")
    bank={r["id"]:r for r in rows}
    gold={r["id"]:r["gold_sql"] for r in read_jsonl(folder/"train_memory.jsonl")}
    req=read_jsonl(RUN/"hard/requests.jsonl")
    output={r["id"]:extract_sql(r["output"]) for r in read_jsonl(RUN/"hard/teacher.jsonl")}
    batch=[bank[r["id"]] for r in req]
    passed=score_sql("train",batch,[output[r["id"]] for r in batch])
    rest=[r for r in batch if not passed[r["id"]]]
    verified=score_sql("train",rest,[gold[r["id"]] for r in rest]) if rest else {}
    data=[]
    for x in req:
        i=x["id"]
        if passed[i] or verified.get(i):
            data.append({**x,"db_id":bank[i]["db_id"],"source":"teacher" if passed[i] else "gold",
                         "sql":output[i] if passed[i] else gold[i]})
    write_jsonl(RUN/"hard/train.jsonl",data)
    print("Residual training labels",dict(Counter(r["source"] for r in data)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("collect","fit","requests","labels"))
    phase=parser.parse_args().phase
    {"collect":collect,"fit":fit,"requests":requests,"labels":labels}[phase]()
