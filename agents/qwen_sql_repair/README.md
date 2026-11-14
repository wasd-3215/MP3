# Qwen SQL Repair

## Compare the feedback agent with rules alone

Use `feedback_submission.py` with a copy of `coder-model.json` that sets
`max_new_tokens` to 256. Keep the model path and offline settings below and
select a fresh log path with `MP3_MODEL_LOG`. For the control, use
`rules_submission.py` with no checkpoint. Run both on validation with
`--workers 1` and score their prediction files with the official scorer.

Both entry points reserve the same tool budget and run the same rules and
name projection review. When these produce no public match, the feedback
agent can request up to four model completions. The prompt demonstrates a
SQL-only answer, includes the expected output and a small preview, and
starts from an executable candidate when available. A later attempt
generates from the question and schema to avoid repeating a faulty draft.
The controller checks each distinct candidate against the public example
before it can replace the rule-based fallback.

## Use the model only as a fallback

From the course package root, select `--method agents/qwen_sql_repair/fallback_submission.py`
with the same model configuration and environment variables described below.
This entry point uses the rules and cached hints from the v4 `a_and_b` controller.
It loads the model only if that controller finishes without a query matching the
public example. On this path the controller reserves one tool call to check a
model candidate and one more if it still needs the schema. Failed model repairs
fall back to the query chosen by the rule-based controller.

Before submitting a public match, the fallback controller checks whether a
name requested by the question is projected as an ID. It substitutes a
uniquely identified name column from the current join and checks the candidate
against the public example within the remaining tool budget.

The fallback entry point also depends on `agents/repair_experiments/submission.py`.
Keep that package path available on `PYTHONPATH` when exporting the fallback.

## Alternative model experiment

Pass `--checkpoint agents/qwen_sql_repair/coder-model.json` to use
`Qwen/Qwen2.5-Coder-0.5B-Instruct` at revision
`ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. The model contains
494,032,768 parameters, which the loader verifies before quantization.
Set `MP3_BASE_MODEL` to this model's local directory. Omitting `--checkpoint`
selects the bundled Qwen3 configuration.

Both configurations use the same controller, prompts, three-completion limit,
160-token output limit, four CPU threads and dynamic INT8 quantization.
The comparison measures replacing the model and its native chat template.
The Coder configuration uses the original public weights without adapters.

From the course package root, run the complete validation experiment in PowerShell
after provisioning the model at the pinned revision.

```powershell
$env:PYTHONPATH = "$PWD/agents/qwen_sql_repair"
$env:MP3_BASE_MODEL = "$PWD/models/Qwen2.5-Coder-0.5B-Instruct/ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
$env:MP3_MODEL_LOG = "$PWD/outputs/qwen25-coder-v1/validation-generations.jsonl"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
& ./.venv/Scripts/python.exe -m mp3_sql.predict --split validation --method agents/qwen_sql_repair/submission.py --checkpoint agents/qwen_sql_repair/coder-model.json --workers 1 --output outputs/qwen25-coder-v1/validation.json
if ($LASTEXITCODE -ne 0) { throw 'Prediction failed' }
& ./.venv/Scripts/python.exe -m mp3_sql.score --split validation --predictions outputs/qwen25-coder-v1/validation.json --output outputs/qwen25-coder-v1/validation-score.json
if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
```

For Linux, set the same environment variables with `export`, use the local model
directory for `MP3_BASE_MODEL`, and run the two Python commands using `python`.
Use a fresh output directory for each experiment so generation logs stay separate.
Export this entire agent directory, including `sql_repair` and the selected model
configuration, with the reproduction instructions. Provision base weights separately.

## Original Qwen3 experiment

This submission uses the pinned public `Qwen/Qwen3-0.6B` model in
`model.json` for offline CPU inference, with dynamic INT8 quantization of
linear layers on x86 (FBGEMM). It uses no adapter. The Python
controller checks the draft and requests the schema if repair is needed.
It tries up to three model completions, then checks up to two cached
course hints. It submits the first query that matches the public check.
On exhaustion it falls back to the first executable checked query,
or the original draft if none ran successfully.

The prompt includes the question, expected columns and row count, compact schema,
latest checked SQL and its feedback. Before checking a new model candidate, the
controller validates read-only SQL and looks for definite table, alias or column
errors. It reports the specific problem on the next generation attempt.
Database execution uses the course tools.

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
