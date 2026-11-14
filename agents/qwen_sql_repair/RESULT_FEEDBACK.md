# SQL Repair Agent · Result feedback

The agent answers a natural-language question by repairing a draft SQLite query.
Each call to `act` returns one action for the official environment to run.

1. Check the exact original draft. Reuse the existing rules and cached hints to
   handle routine repairs and review known cases where the public match can be
   misleading, including empty results. Reserve one call to check a model
   candidate and another for schema when needed.
2. If the rules finish without a public match, load the local Qwen model. Give
   it the question, schema and foreign keys, plus feedback from the best prior
   candidate and the latest check. Rank prior candidates by execution success,
   column-count difference and row-count difference, favoring newer checks on ties.
3. If both results are complete and have the same number of columns, report
   missing and unexpected rows, preserving duplicate counts. Report a pure
   ordering mismatch when row order matters. With a truncated result, show only
   counts and previews. On the third model attempt, ask for a fresh query from
   the question and schema.
4. Parse the model output as one read-only SQL query, reject repeated candidates
   and definite schema errors, and check valid candidates with the official tool.
   Submit a model candidate only if it passes the public check. Otherwise submit
   the existing controller's fallback when either budget is exhausted.

The environment permits eight charged tool calls. This agent permits four model
completions of up to 256 new tokens each. The model receives task data in a JSON
payload, and control-token prefixes are escaped. The model proposes SQL while the
controller chooses actions. The official executor enforces read-only execution.
Public matches can still fail on the other grading instances.

## Reproduce on Windows

Run from the course package root. Use the project virtual environment and the
already provisioned `Qwen/Qwen2.5-Coder-0.5B-Instruct` snapshot declared in
`result-feedback-model.json`. The model runs offline with CPU INT8 and no adapter.
Choose a fresh log path for each run because generation records are appended.

```powershell
$env:PYTHONPATH = "$PWD/agents/qwen_sql_repair"
$env:MP3_BASE_MODEL = "$PWD/models/Qwen2.5-Coder-0.5B-Instruct/ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MP3_MODEL_LOG = "$PWD/outputs/qwen25-result-feedback-v1/validation-generations.jsonl"
& ./.venv/Scripts/python.exe -m mp3_sql.predict --split validation --method agents/qwen_sql_repair/result_feedback_submission.py --workers 1 --output outputs/qwen25-result-feedback-v1/validation.json
if ($LASTEXITCODE -ne 0) { throw 'Prediction failed' }
& ./.venv/Scripts/python.exe -m mp3_sql.score --split validation --predictions outputs/qwen25-result-feedback-v1/validation.json --output outputs/qwen25-result-feedback-v1/validation-score.json
```

For the existing model baseline, run the same split with
`feedback_submission.py` and pass `--checkpoint agents/qwen_sql_repair/result-feedback-model.json`.
Give the baseline its own prediction, score and generation log paths. The two
entry points use the same rules, model and limits. Their prompts differ in how
they present and prioritize execution feedback.

## Validation

The official scorer required all three instances to pass for each of the 120
validation tasks. The model configuration, bank hash and scorer hash match
between the two runs.

| Agent | Correct | Mean tool calls | Model completions | Prediction wall time |
| --- | ---: | ---: | ---: | ---: |
| Existing feedback agent | 94/120 | 2.48 | 35 | 227.8 s |
| Result feedback agent | 92/120 | 2.52 | 43 | 344.5 s |

Both runs called the model on 11 tasks. The result feedback agent lost two
correct answers and gained none. This comparison measures the entire prompt
change, including the structured context and candidate tie-break, so it
cannot isolate the contribution of the row differences. The existing prompt
remains the choice for submission based on these validation results. The
experimental entry point was evaluated on validation only.
