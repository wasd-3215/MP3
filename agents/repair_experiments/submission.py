"""Compare three extensions to the course hint workflow."""

import json
import re
from collections import Counter

from sqlglot import exp

from mp3_sql.sqlite_tool import validate_sql


FEATURES = {"empty_review", "rules", "retrieval"}
DISTINCT = re.compile(r"\b(distinct|unique|without duplicates)\b", re.I)
QUANTITIES = {
    exp.GTE: r"\bat least\b", exp.LTE: r"\bat most\b",
    exp.GT: r"\b(more than|greater than|above|over)\b",
    exp.LT: r"\b(fewer than|less than|below|under)\b",
}
FIRST_NAMES = {"fname", "firstname", "givenname", "firstnm"}
LAST_NAMES = {"lname", "lastname", "surname", "familyname", "lastnm"}


def parse(sql):
    try:
        return validate_sql(sql)
    except ValueError:
        return None


def key(query):
    return query.sql(dialect="sqlite", comments=False)


def field_name(name):
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def projection_labels(projection):
    value = projection.unalias()
    labels = {field_name(projection.alias_or_name)}
    if isinstance(value, exp.Column):
        labels.add(field_name(value.name))
    if isinstance(value, exp.AggFunc):
        labels.add(field_name(value.sql_name() + (value.this.name if value.this else "")))
    return labels - {""}


def projection_order(query, expected_columns):
    if not expected_columns or query.args.get("order") or query.args.get("group"):
        clauses = (query.args.get("order"), query.args.get("group"))
        if not expected_columns or any(
            isinstance(item.this if isinstance(item, exp.Ordered) else item, exp.Literal)
            for clause in clauses if clause for item in clause.expressions
        ):
            return None
    labels = [projection_labels(item) for item in query.expressions]
    positions = []
    for name in expected_columns:
        label = field_name(re.sub(r"\b\w+\.", "", name))
        hits = [index for index, options in enumerate(labels) if label in options]
        if len(hits) != 1 or hits[0] in positions:
            return None
        positions.append(hits[0])
    if positions == list(range(len(labels))):
        return None
    return positions


def apply_projection(query, positions):
    result = query.copy()
    result.set("expressions", [query.expressions[i].copy() for i in positions])
    return result


def name_filters(query, question):
    for condition in query.find_all(exp.EQ):
        column, value = condition.this, condition.expression
        if not isinstance(column, exp.Column) or not isinstance(value, exp.Literal):
            continue
        if not value.is_string or field_name(column.name) not in FIRST_NAMES | LAST_NAMES:
            continue
        parts = value.this.split()
        if len(parts) == 2 and value.this.casefold() in question.casefold():
            yield condition, column, parts


def name_repair(query, question, schema):
    available = {
        item["name"].casefold(): [col["name"] for col in item["columns"]]
        for item in schema
    }
    revised = query.copy()
    changed = False
    for condition, column, (given, surname) in list(name_filters(revised, question)):
        scope = condition.find_ancestor(exp.Select)
        if scope is None:
            continue
        sources = [
            source for source in scope.find_all(exp.Table)
            if source.find_ancestor(exp.Select) is scope
            and (not column.table or source.alias_or_name.casefold() == column.table.casefold())
        ]
        choices = []
        for table in sources:
            names = available.get(table.name.casefold(), [])
            first = [name for name in names if field_name(name) in FIRST_NAMES]
            last = [name for name in names if field_name(name) in LAST_NAMES]
            if len(first) == len(last) == 1 and column.name.casefold() in {
                first[0].casefold(), last[0].casefold()
            }:
                choices.append((table, first[0], last[0]))
        if len(choices) != 1:
            continue
        table, first, last = choices[0]
        qualifier = column.table or (table.alias_or_name if len(sources) > 1 else None)
        condition.replace(exp.and_(
            exp.EQ(this=exp.column(first, table=qualifier), expression=exp.Literal.string(given)),
            exp.EQ(this=exp.column(last, table=qualifier), expression=exp.Literal.string(surname)),
        ))
        changed = True
    return revised if changed else None


def count_having(query, question):
    where = query.args.get("where")
    if where is None or query.args.get("having") or query.args.get("group"):
        return None
    condition = where.this
    if type(condition) not in QUANTITIES or not re.search(QUANTITIES[type(condition)], question, re.I):
        return None
    if not isinstance(condition.this, exp.Count) or not isinstance(condition.expression, exp.Literal):
        return None
    if not all(isinstance(item.unalias(), exp.Column) for item in query.expressions):
        return None
    result = query.group_by(*(item.unalias().copy() for item in query.expressions))
    result.set("where", None)
    return result.having(condition.copy())


def edits(query, question, expected, schema=()):
    if not isinstance(query, exp.Select):
        return {}
    result = {}
    positions = projection_order(query, expected)
    if positions is not None:
        operation = "trim_projection" if len(positions) < len(query.expressions) else "reorder_projection"
        result[operation] = apply_projection(query, positions)
    if not query.args.get("distinct") and DISTINCT.search(question):
        result["add_distinct"] = query.distinct()
    result["count_having"] = count_having(query, question)
    if schema:
        result["split_name"] = name_repair(query, question, schema)
    return {operation: candidate for operation, candidate in result.items() if candidate is not None}


def comparison_edits(query, question):
    if not isinstance(query, exp.Select) or query.args.get("where") is None:
        return {}
    condition = query.args["where"].this
    if type(condition) not in QUANTITIES or not isinstance(condition.expression, exp.Literal):
        return {}
    result = {}
    for operator, cue in QUANTITIES.items():
        if type(condition) is operator or not re.search(cue, question, re.I):
            continue
        candidate = query.copy()
        candidate.set("where", exp.Where(this=operator(
            this=condition.this.copy(), expression=condition.expression.copy()
        )))
        result[f"comparison:{type(condition).key}:{operator.key}"] = candidate
    return result


def training_edits(examples):
    support = Counter()
    for example in examples:
        before, after = parse(example["issue_sql"]), parse(example["gold_sql"])
        if not isinstance(before, exp.Select) or not isinstance(after, exp.Select):
            continue
        old_labels = [projection_labels(item) for item in before.expressions]
        new_labels = [projection_labels(item) for item in after.expressions]
        if new_labels and old_labels != new_labels and all(
            sum(bool(new & old) for old in old_labels) == 1 for new in new_labels
        ):
            if len(new_labels) < len(old_labels):
                support["trim_projection"] += 1
            elif len(new_labels) == len(old_labels):
                support["reorder_projection"] += 1
        if not before.args.get("distinct") and after.args.get("distinct"):
            support["add_distinct"] += 1
        if not before.args.get("having") and after.args.get("having"):
            support["count_having"] += 1
        old_where, new_where = before.args.get("where"), after.args.get("where")
        if old_where is not None and new_where is not None:
            first, second = type(old_where.this), type(new_where.this)
            if first in QUANTITIES and second in QUANTITIES and first is not second:
                support[f"comparison:{first.key}:{second.key}"] += 1
    return support


def empty_issues(query, question, expected):
    if not isinstance(query, exp.Select):
        return set()
    issues = set(edits(query, question, expected)) & {
        "add_distinct", "reorder_projection", "trim_projection", "count_having",
    }
    if any(name_filters(query, question)):
        issues.add("split_name")
    return issues


class ExperimentAgent:
    def __init__(self, features):
        self.features = features

    def act(self, observation):
        draft = observation["issue_sql"]
        remaining = observation["remaining"]
        history = observation["history"]
        checks = [event for event in history if event["tool"] == "check"]
        if not checks:
            return {"tool": "check" if remaining else "submit", "sql": draft}

        question = observation["task"]["question"]
        expected = observation["example"]["columns"]
        parsed = {event["sql"]: parse(event["sql"]) for event in checks}
        matches = [event for event in checks if event["observation"]["matches_example"]]
        reviewing = False
        if matches:
            best = matches[0]
            if "empty_review" in self.features and best["observation"]["row_count"] == 0:
                first_issues = empty_issues(parsed[best["sql"]], question, expected)
                reviewing = bool(first_issues)
                for candidate in matches[1:]:
                    issues = empty_issues(parsed[candidate["sql"]], question, expected)
                    if issues < first_issues:
                        best, first_issues = candidate, issues
                reviewing = reviewing and bool(first_issues)
            fallback = best["sql"]
            if not reviewing:
                return {"tool": "submit", "sql": fallback}
        else:
            fallback = next((event["sql"] for event in checks if event["observation"]["ok"]), draft)
        if not remaining:
            return {"tool": "submit", "sql": fallback}

        responses = {event["tool"]: event["observation"] for event in history}
        tried = {key(query) for query in parsed.values() if query is not None}
        if "repair_hint" not in responses:
            return {"tool": "repair_hint"}
        for sql in responses["repair_hint"]:
            query = parse(sql)
            if query is not None and key(query) not in tried:
                return {"tool": "check", "sql": sql}

        seeds = [parsed[draft]]
        seeds.extend(parsed[event["sql"]] for event in checks[1:] if event["observation"]["ok"])
        if reviewing:
            query = parsed[fallback]
            if any(name_filters(query, question)) and "schema" not in responses and remaining > 1:
                return {"tool": "schema"}
            repairs = edits(query, question, expected, responses.get("schema", ()))
            for candidate in repairs.values():
                if key(candidate) not in tried and empty_issues(candidate, question, expected) < first_issues:
                    return {"tool": "check", "sql": key(candidate)}
            return {"tool": "submit", "sql": fallback}

        if "rules" in self.features:
            for query in seeds:
                for candidate in edits(query, question, expected).values():
                    if key(candidate) not in tried:
                        return {"tool": "check", "sql": key(candidate)}

        if "retrieval" in self.features:
            if "retrieve" not in responses and remaining > 1:
                return {"tool": "retrieve", "query": f"{question}\n{draft}"[:2000]}
            support = training_edits(responses.get("retrieve", ()))
            for operation, _ in support.most_common():
                for query in seeds:
                    possible = edits(query, question, expected) | comparison_edits(query, question)
                    candidate = possible.get(operation)
                    if candidate is not None and key(candidate) not in tried:
                        return {"tool": "check", "sql": key(candidate)}

        return {"tool": "submit", "sql": fallback}


def create_agent(checkpoint=None):
    if checkpoint is None:
        return ExperimentAgent(FEATURES)
    features = frozenset(json.loads(checkpoint.read_text(encoding="utf-8"))["features"])
    if not features <= FEATURES:
        raise ValueError("Unknown repair experiment feature")
    return ExperimentAgent(features)
