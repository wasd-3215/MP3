"""D2 independent generation followed by at most one feedback-based repair."""
import json
import re

from sqlglot.errors import OptimizeError

from agents.distill_d.empty_submission import EmptyRoute, independent_messages
from mp3_sql.sqlite_tool import validate_sql
from sql_repair.controller import extract_sql, sql_key
from sql_repair.schema_checks import schema_error


def generation_messages(question, columns, schema):
    messages = independent_messages(question, columns, schema)
    descriptions = []
    names = {"count": "number of", "avg": "average of", "sum": "sum of",
             "max": "maximum of", "min": "minimum of"}
    for position, column in enumerate(columns, 1):
        agg = re.fullmatch(r"(count|sum|avg|min|max)\s*\((.*)\)", column.strip(), re.I)
        if agg:
            argument = "rows" if agg[2].strip() == "*" else agg[2]
            column = f"{names[agg[1].lower()]} {argument}"
        descriptions.append(f"{position}. {column}")
    before, schema_text = messages[1]["content"].rsplit("\nSchema:\n", 1)
    question_text = before.rsplit("\nRequested output columns:", 1)[0]
    outputs = "\n".join(descriptions).replace("<|", r"\u003c|")
    messages[1]["content"] = f"{question_text}\nReturn these expressions in order:\n{outputs}\nSchema:\n{schema_text}"
    messages[0]["content"] += " Write aggregate expressions directly, for example SELECT COUNT(*) FROM orders."
    return messages


def static_failure(sql, schema):
    try:
        return schema_error(validate_sql(sql), schema)
    except (ValueError, OptimizeError) as exc:
        return str(exc)[:500]


def repair_messages(first, sql, feedback):
    data = json.dumps({"failed_sql": sql, "feedback": feedback}, ensure_ascii=False)
    return [first[0], {"role": "user", "content": first[1]["content"] +
            "\nPrevious attempt and observed problem:\n" + data.replace("<|", r"\u003c|") +
            "\nCorrect the identified problem. Return one complete SQLite SELECT."}]


def feedback_for(result, example):
    if result["error"]:
        return result["error"]["message"]
    return {"actual_columns": result["columns"], "actual_row_count": result["row_count"],
            "actual_preview": result["rows"][:2], "expected_columns": example["columns"],
            "expected_row_count": example["row_count"], "expected_preview": example["rows"][:2]}


class TwoDraftRoute(EmptyRoute):
    candidate_checks = 2
    build_messages = staticmethod(generation_messages)

    def __init__(self, checkpoint):
        super().__init__(checkpoint)
        self.drafts = []

    def act(self, obs):
        action = super().act(obs)
        if obs["example"]["row_count"] != 0 or self.model_sql is None:
            return action
        if not self.drafts:
            self.drafts.append(self.model_sql)
        if action["tool"] != "submit" or len(self.drafts) == 2:
            return action
        schema = next(e["observation"] for e in obs["history"] if e["tool"] == "schema")
        first = self.model_sql
        problem = static_failure(first, schema)
        if not problem:
            checked = next((e["observation"] for e in reversed(obs["history"]) if e["tool"] == "check"
                            and sql_key(e["sql"]) == sql_key(first)), None)
            if checked is None or checked["matches_example"]:
                return action
            problem = feedback_for(checked, obs["example"])
        if not obs["remaining"]:
            return action
        messages = generation_messages(obs["task"]["question"], obs["example"]["columns"], schema)
        output = self.original.load_model().generate(obs["task"]["id"], 2, repair_messages(messages, first, problem))
        self.model_sql = extract_sql(output)
        self.drafts.append(self.model_sql)
        return super().act(obs)


def create_agent(checkpoint=None):
    return TwoDraftRoute(checkpoint)
