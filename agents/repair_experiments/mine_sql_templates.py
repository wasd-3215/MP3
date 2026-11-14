"""Mine schema-independent edits from the official training pairs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from sqlglot import exp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agents.repair_experiments.submission import TEMPLATE_CLAUSES, key, parse, template_shape


def mine(training):
    counts = Counter()
    for line in training.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not row["id"].startswith("train-"):
            raise ValueError("Expected only training pairs")
        before, after = parse(row["issue_sql"]), parse(row["gold_sql"])
        shape, slots = template_shape(before, TEMPLATE_CLAUSES)
        target, _ = template_shape(after, TEMPLATE_CLAUSES, slots)
        if shape is None or target is None:
            continue
        sources = [
            [table.name.casefold() for table in query.find_all(exp.Table)]
            for query in (before, after)
        ]
        if sources[0] != sources[1]:
            continue
        changed = tuple(clause for clause in TEMPLATE_CLAUSES if shape.args.get(clause) != target.args.get(clause))
        if not changed:
            continue
        context = tuple(clause for clause in TEMPLATE_CLAUSES if clause in changed or clause == "expressions")
        # Bind again using just the matching context so unrelated clauses may differ.
        shape, slots = template_shape(before, context)
        target, _ = template_shape(after, context, slots)
        if shape is not None and target is not None:
            counts[(context, key(shape), key(target), changed)] += 1
    return [
        {"context": context, "before": before, "after": after, "changed": changed, "support": count}
        for (context, before, after, changed), count in sorted(counts.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    training = Path("mp3_sql/data/train_memory.jsonl")
    config = json.loads(args.base_config.read_text(encoding="utf-8"))
    config.update(templates=mine(training), training_sha256=sha256(training.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(config['templates'])} distinct edit templates.")


if __name__ == "__main__":
    main()
