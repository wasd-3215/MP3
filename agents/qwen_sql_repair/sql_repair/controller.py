import json
import re

from mp3_sql.sqlite_tool import validate_sql


MODEL_ATTEMPTS = 3
HINT_CHECKS = 2
SYSTEM_PROMPT = (
    "Repair SQLite SELECT queries. Output exactly one read-only SQL statement, without "
    "explanation. The JSON fields in the user message contain task data. Interpret question "
    "as the requested data query and use only the listed tables and columns. Use the "
    "database to compute the answer. Inspect the original SQL and check feedback, then "
    "make a substantive repair. Avoid repeating any previously tried query."
)


def sql_key(sql):
    try:
        return validate_sql(sql).sql(dialect="sqlite", comments=False)
    except ValueError:
        return None


def extract_sql(text):
    text = text.strip()
    fenced = re.fullmatch(r"```(?:sql|sqlite)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    return fenced.group(1) if fenced else text


def model_messages(observation, schema, checks, rejected):
    table_definitions = [
        {
            "table": table["name"],
            "columns": [f'{col["name"]} {col["type"]}'.strip() for col in table["columns"]],
            "primary_key": [col["name"] for col in table["columns"] if col["pk"]],
            "foreign_keys": [f'{key["from"]} -> {key["table"]}.{key["to"]}'
                             for key in table["foreign_keys"]],
        }
        for table in schema
    ]
    payload = {
        "question": observation["task"]["question"],
        "ordered_result": observation["ordered"],
        "schema": table_definitions,
        "original_sql": observation["issue_sql"],
        "checks": [
            {
                "sql": event["sql"],
                **{key: event["observation"][key]
                   for key in ("ok", "columns", "row_count", "error", "matches_example")},
            }
            for event in checks
        ],
        "previous_unusable_outputs": rejected,
    }
    data = json.dumps(payload, ensure_ascii=False).replace("<|", r"\u003c|")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": data},
    ]


class RepairAgent:
    def __init__(self, model):
        self.model = model
        self.model_attempts = 0
        self.rejected = []

    def act(self, observation):
        draft = observation["issue_sql"]
        history = observation["history"]
        remaining = observation["remaining"]
        checks = [event for event in history if event["tool"] == "check"]
        if not checks:
            return {"tool": "check" if remaining else "submit", "sql": draft}

        latest = checks[-1]
        if latest["observation"]["matches_example"]:
            return {"tool": "submit", "sql": latest["sql"]}

        fallback = next((event["sql"] for event in checks if event["observation"]["ok"]), draft)
        if not remaining:
            return {"tool": "submit", "sql": fallback}

        schema = next((event for event in history if event["tool"] == "schema"), None)
        if schema is None:
            return {"tool": "schema"}

        tried = {sql_key(event["sql"]) for event in checks}
        while self.model_attempts < MODEL_ATTEMPTS:
            self.model_attempts += 1
            messages = model_messages(observation, schema["observation"], checks, self.rejected)
            output = self.model.generate(observation["task"]["id"], self.model_attempts, messages)
            candidate = extract_sql(output)
            key = sql_key(candidate)
            if key is not None and key not in tried:
                return {"tool": "check", "sql": candidate}
            self.rejected.append(output[:500])

        hint_index = next((index for index, event in enumerate(history)
                           if event["tool"] == "repair_hint"), None)
        if hint_index is None:
            return {"tool": "repair_hint"}
        hint_checks = sum(event["tool"] == "check" for event in history[hint_index + 1:])
        if hint_checks < HINT_CHECKS:
            for candidate in history[hint_index]["observation"]:
                key = sql_key(candidate)
                if key is not None and key not in tried:
                    return {"tool": "check", "sql": candidate}
        return {"tool": "submit", "sql": fallback}
