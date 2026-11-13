# Qwen SQL Repair

This submission uses the pinned public `Qwen/Qwen3-0.6B` model in
`model.json` for offline CPU inference, with dynamic INT8 quantization of
linear layers on x86 (FBGEMM). It uses no adapter. The Python
controller checks the draft and requests the schema if repair is needed.
It tries up to three model completions, then checks up to two cached
course hints. It submits the first query that matches the public check.
On exhaustion it falls back to the first executable checked query,
or the original draft if none ran successfully.

The prompt includes the question, schema, original draft and check
feedback (execution status, columns, row count, errors and match flag).
It omits the public result preview, returned rows and training examples.
The controller treats model output as a single read-only SQL candidate,
deduplicates tried SQL and leaves database execution to the course tools.

## Reproduce locally

Use Python 3.11 or 3.12. Install `requirements.txt` from this directory.
On a CPU-only machine, install the matching PyTorch CPU build first.
Provision the pinned model files separately and set `MP3_BASE_MODEL`
to their directory. See the project-root `models/README.md`.

Run from the course package root in PowerShell:

```powershell
& .\scripts\run-qwen-evaluation.ps1
```

The script runs validation and test with one prediction worker. Each run
has its own folder under `outputs/` containing the model configuration,
official predictions and scores, and per-completion prompts, outputs,
token counts, timings and actual parameter count.
For manual scoring on Windows, set `PYTHONUTF8=1` so the course scorer
reads the UTF-8 prediction file correctly.
If the starter's score files are in `outputs/`, compare against them with
`python scripts/summarize-qwen-evaluation.py outputs/<run-name>`. This
writes `summary.json` beside the unchanged official score files.

On Linux, from the course package root with the pinned model already
downloaded:

```bash
export MP3_BASE_MODEL=/absolute/path/to/local/checkpoint
export PYTHONPATH="$PWD/agents/qwen_sql_repair"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUTF8=1
run=outputs/qwen-local
mkdir -p "$run"
for split in validation test; do
  MP3_MODEL_LOG="$run/$split-generations.jsonl" python -m mp3_sql.predict \
    --split "$split" --method agents/qwen_sql_repair/submission.py \
    --workers 1 --output "$run/$split.json" || exit
  python -m mp3_sql.score --split "$split" --predictions "$run/$split.json" \
    --output "$run/$split-score.json" || exit
done
```
