from collections import Counter
import json
from pathlib import Path
import numpy as np

from agents.repair_trials.objection import evidence
from mp3_sql.common import load_bank,read_jsonl,write_json
from mp3_sql.environment import Tools,Episode
from sql_repair.controller import sql_key


def main():
    root=Path("outputs/ordered-trials")
    hold=set(json.loads((root/"ranker-fit.json").read_text())["holdout_databases"])
    rows,manifest,folder=load_bank("train")
    bank={r["id"]:r for r in rows}
    tools=Tools(folder,manifest)
    X=[]; mass=[]
    for rec in read_jsonl(root/"train-pool.jsonl"):
        if rec["db_id"] in hold:continue
        pool=[c for c in rec["candidates"] if c["public"]]
        if len({c["passed"] for c in pool})<2:continue
        row=bank[rec["id"]]
        ep=Episode(row,tools); ep.step({"tool":"check","sql":row["issue_sql"]}); ep.step({"tool":"repair_hint"})
        votes=Counter(sql_key(s) for s in ep.trace[-1]["observation"])
        vec=[np.array(evidence(c["sql"],row["question"],row["example"]["columns"],votes)) for c in pool]
        pairs=[vec[i]-vec[j] for i,a in enumerate(pool) for j,b in enumerate(pool) if a["passed"] and not b["passed"]]
        X.extend(pairs); mass.extend([1/len(pairs)]*len(pairs))
    x=np.stack(X);m=np.array(mass);m/=m.sum();beta=np.zeros(x.shape[1])
    for _ in range(600):
        beta+=0.3*(x.T@(m/(1+np.exp(np.clip(x@beta,-40,40))))-0.05*beta)
    write_json(Path(__file__).with_name("objection-weights.json"),{"weights":beta.tolist(),"pairs":len(X),
               "train_tasks_with_pairs":round(sum(mass))})
    print("Training pairs:",len(X))


if __name__=="__main__":main()
