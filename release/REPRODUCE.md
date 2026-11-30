# Reproduce the frozen SQL repair agent

Use the unchanged DASE7506 MP3 student package and an x86-64 CPU supporting FBGEMM. Unzip the source ZIP into a separate directory. Start in the course package root in Bash, with Python 3.11. Commands below assume the ZIP is extracted to the sibling directory `submission`. Keep the archived outputs intact.

## Provision once, before the offline run

```bash
export SRC="$(cd ../submission && pwd)"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r "$SRC/requirements.txt"
export MP3_BASE_MODEL="$PWD/models/qwen25-coder-0.5b"
huggingface-cli download Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --revision ea3f2471cf1b1f0db85067f1ef93848e38e88c25 \
  --local-dir "$MP3_BASE_MODEL"
```

## Run offline

```bash
export PYTHONPATH="$SRC:$SRC/agents/qwen_sql_repair"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUTF8=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m mp3_sql.check_data
RUN="$(mktemp -d "$PWD/reproduction.XXXXXX")"
for SPLIT in validation test; do
  export MP3_MODEL_LOG="$RUN/$SPLIT-generations.jsonl"
  python -m mp3_sql.predict --split "$SPLIT" --workers 1 \
    --method "$SRC/agents/repair_trials/live.py" \
    --checkpoint "$SRC/agents/qwen_sql_repair/result-feedback-model.json" \
    --output "$RUN/$SPLIT.json" || exit 1
  python -m mp3_sql.score --split "$SPLIT" --workers 4 \
    --predictions "$RUN/$SPLIT.json" --output "$RUN/$SPLIT-score.json" || exit 1
done
```

Expected validation 98/120 and test 175/240. The scorer compares results across three instances per task and verifies the tool trace. Wall times and output digests can change between runs. To replay the archived test predictions only, run:

```bash
python -m mp3_sql.score --split test --workers 4 \
  --predictions "$SRC/outputs/test.json" --output "$RUN/replayed-test-score.json"
```

## Refit the two non-LLM rankers (optional)

Use a writable copy of the export for refitting. Start from the same course root, with the environment above and a fresh `outputs/ordered-trials` directory. Install `numpy==2.4.6` for this step. The collection stage replaces model generation with a capture stub and scores training candidates on the three training instances.

```bash
mkdir -p outputs/ordered-trials
python -m agents.ordered_trials.offline collect
python -m agents.ordered_trials.offline fit
cp outputs/ordered-trials/ranker.json "$SRC/agents/ordered_trials/ranker.json"
python -m agents.repair_trials.fit
```

The exported inference route uses the two included JSON weight files and the unmodified base model. See `records/` for fitting diagnostics, validation ablations, per-stage resource measurements and model generation logs.