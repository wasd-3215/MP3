import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random

from agents.distill_d.empty_submission import independent_messages
from agents.distill_d.submission import create_agent as old_agent
from agents.distill_d2.submission import feedback_for, generation_messages, repair_messages, static_failure
from mp3_sql.common import BUDGET, PROTOCOL, digest, load_bank, read_jsonl, write_json, write_jsonl
from mp3_sql.environment import Tools
from mp3_sql.score import load_cases, score_document
from sql_repair.controller import extract_sql, sql_key

RUN = Path("outputs/distill-d2")
SEED = 7506


def score(split, rows, predictions):
    _, manifest, folder = load_bank(split)
    cases, root = load_cases(split, folder)
    document = {"protocol": PROTOCOL, "budget": BUDGET, "bank_sha256": cases["bank_sha256"],
                "manifest_sha256": digest(folder / "manifest.json"), "predictions": predictions}
    result = score_document(document, rows, manifest, folder, {**cases, "ids": [r["id"] for r in rows]}, root)
    return {r["id"]: r["passed"] for r in result["per_question"]}


def score_sql(split, rows, sqls):
    predictions = [{"id": r["id"], "sql": s, "tool_calls": 0, "trace": [{"tool": "submit", "sql": s}]}
                   for r, s in zip(rows, sqls, strict=True)]
    return score(split, rows, predictions)


def prepare():
    rng = random.Random(SEED)
    rows, manifest, folder = load_bank("train")
    tools = Tools(folder, manifest)
    empty = [r for r in rows if r["example"]["row_count"] == 0]
    old_dbs = {r["db_id"] for r in read_jsonl("outputs/distill-d/train.jsonl")}
    unseen = sorted({r["db_id"] for r in empty} - old_dbs)
    rng.shuffle(unseen)
    hold = set()
    for db in unseen:
        hold.add(db)
        if sum(r["db_id"] in hold for r in empty) >= 12:
            break
    dev = [r for r in empty if r["db_id"] not in hold]
    extra = [r for r in rows if r["db_id"] not in hold and r["example"]["row_count"] and
             any(op in r["issue_sql"].upper() for op in (" JOIN ", "COUNT(", "NOT IN", "GROUP BY"))]
    rng.shuffle(extra)
    all_dev = dev + extra[:24]
    probes = [r["id"] for r in all_dev if any("(" in c for c in r["example"]["columns"])][:10]
    sample = rng.sample([r["id"] for r in dev if r["id"] not in probes], 24)
    split = {"seed": SEED, "holdout_dbs": sorted(hold), "holdout": [r["id"] for r in empty if r["db_id"] in hold],
             "development": [r["id"] for r in all_dev], "aggregate_probe": probes, "student_sample": probes + sample}
    write_json(RUN / "split.json", split)
    write_jsonl(RUN / "first-requests.jsonl", [
        {"id": r["id"], "messages": generation_messages(r["question"], r["example"]["columns"], tools.schema(r))}
        for r in all_dev])
    print({k:len(v) for k,v in split.items() if isinstance(v,list)})


def probe():
    rows, manifest, folder = load_bank("train")
    bank = {r["id"]: r for r in rows}
    tools = Tools(folder, manifest)
    split = json.loads((RUN / "split.json").read_text())
    model = old_agent().load_model()
    tally = {}
    failed = []
    for style, ids, fn in (("old", split["aggregate_probe"], independent_messages),
                           ("new", split["student_sample"], generation_messages)):
        items = []
        for i in ids:
            r = bank[i]
            schema = tools.schema(r)
            msg = fn(r["question"], r["example"]["columns"], schema)
            sql = extract_sql(model.generate(i, 1, msg))
            error = static_failure(sql, schema)
            if not error:
                result = tools.query(r, sql, True)
                if not result["matches_example"]:
                    error = feedback_for(result, r["example"])
            if style == "new" and error:
                failed.append({"id": i, "messages": repair_messages(msg, sql, error)})
            items.append({"id": i, "sql": sql, "parses": sql_key(sql) is not None})
        selected = [x for x in items if x["id"] in split["aggregate_probe"]]
        passed = score_sql("train", [bank[x["id"]] for x in selected], [x["sql"] for x in selected])
        tally[style] = {"n": len(selected), "parses": sum(x["parses"] for x in selected),
                        "correct": sum(passed.values())}
        write_jsonl(RUN / f"probe-{style}.jsonl",items)
    write_json(RUN / "probe-summary.json", tally)
    write_jsonl(RUN / "repair-requests.jsonl", failed)
    print(tally, "repair requests", len(failed))


def build():
    rows, manifest, folder = load_bank("train")
    bank = {r["id"]:r for r in rows}
    gold = {r["id"]:r["gold_sql"] for r in read_jsonl(folder / "train_memory.jsonl")}
    labels = []
    for phase in ("first", "repair"):
        reqs = read_jsonl(RUN / f"{phase}-requests.jsonl")
        outputs = {r["id"]: extract_sql(r["output"]) for r in read_jsonl(RUN / f"{phase}-teacher.jsonl")}
        subset = [bank[x["id"]] for x in reqs]
        passed = score_sql("train", subset, [outputs[r["id"]] for r in subset])
        pending = [r for r in subset if not passed[r["id"]]]
        gold_pass = score_sql("train", pending, [gold[r["id"]] for r in pending]) if pending else {}
        for x in reqs:
            i = x["id"]
            if passed[i] or gold_pass.get(i):
                labels.append({**x, "db_id":bank[i]["db_id"], "task":phase,
                               "sql":outputs[i] if passed[i] else gold[i],
                               "source":"teacher" if passed[i] else "gold"})
    write_jsonl(RUN / "train.jsonl", labels)
    counts = Counter(r["task"] + "_" + r["source"] for r in labels)
    write_json(RUN / "provenance.json", {"counts": counts, "teacher":"qwen3-coder-flash-2025-07-28",
               "split":"train", "dataset_sha256":digest(RUN / "train.jsonl")})
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare","probe","build"])
    phase = parser.parse_args().phase
    if phase == "probe":
        os.environ["MP3_MODEL_LOG"] = str(RUN / "probe-generations.jsonl")
    {"prepare":prepare, "probe":probe, "build":build}[phase]()
