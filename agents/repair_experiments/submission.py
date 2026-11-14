"""Compare optional extensions to the course hint workflow."""

import json
import re
from collections import Counter
from functools import lru_cache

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



COLUMN_ERROR = re.compile(r"\bno such column: ([\w.]+)", re.I)
GROUP_COUNT = re.compile(
    r"\b(?:that|which)\s+(?:have|has)\s+"
    r"(?P<bound>at least|at most|more than|fewer than|exactly)\s+"
    r"(?P<number>\d+|one|two|three|four|five)\s+(?P<entity>\w+)[?.!]?$", re.I
)
COUNT_BOUNDS = {
    "at least": exp.GTE, "at most": exp.LTE, "more than": exp.GT,
    "fewer than": exp.LT, "exactly": exp.EQ,
}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def repair_missing_column(query, message, tables):
    match = COLUMN_ERROR.search(message)
    if match is None or query is None:
        return None
    qualifier, _, name = match[1].casefold().rpartition(".")
    revised = query.copy()
    for scope in revised.find_all(exp.Select):
        sources = {
            table.alias_or_name.casefold(): table
            for table in scope.find_all(exp.Table)
            if table.find_ancestor(exp.Select) is scope
            and table.name.casefold() in tables
        }
        if not sources:
            continue
        columns = [
            column for column in scope.find_all(exp.Column)
            if column.find_ancestor(exp.Select) is scope
            and column.name.casefold() == name
            and column.table.casefold() == qualifier
        ]
        if not columns:
            continue
        choices = [
            (table, field["name"])
            for alias, table in sources.items()
            for field in tables[table.name.casefold()]["columns"]
            if field["name"].casefold() == name and alias != qualifier
        ]
        if len(choices) == 1 and (not qualifier or qualifier not in tables):
            table, field = choices[0]
            for column in columns:
                column.replace(exp.column(field, table=table.alias_or_name, quoted=True))
            return revised
        if qualifier in sources or qualifier not in tables:
            continue
        target = tables[qualifier]
        if not any(field["name"].casefold() == name for field in target["columns"]):
            continue
        edges = set()
        for table in sources.values():
            for fk in tables[table.name.casefold()]["foreign_keys"]:
                if fk["table"].casefold() == qualifier:
                    edges.add((table.alias_or_name, fk["from"], fk["to"]))
            for fk in target["foreign_keys"]:
                if fk["table"].casefold() == table.name.casefold():
                    edges.add((table.alias_or_name, fk["to"], fk["from"]))
        if len(edges) == 1:
            alias, source_field, target_field = next(iter(edges))
            scope.join(
                exp.to_table(target["name"]),
                on=exp.EQ(
                    this=exp.column(source_field, table=alias, quoted=True),
                    expression=exp.column(target_field, table=target["name"], quoted=True),
                ),
                copy=False,
            )
            return revised
    return None


def repair_group_count(query, question, tables):
    match = GROUP_COUNT.search(question)
    if match is None or not isinstance(query, exp.Select) or query.args.get("group"):
        return None
    projections = [item.unalias() for item in query.expressions]
    if not projections or not all(isinstance(item, exp.Column) for item in projections):
        return None
    source = query.args.get("from")
    if source is None or not isinstance(source.this, exp.Table):
        return None
    table = tables.get(source.this.name.casefold())
    if table is None:
        return None
    entity = match["entity"].casefold()
    root = field_name(table["name"])
    if entity not in {root, root + "s", root + "es", root.removesuffix("y") + "ies", "records"}:
        return None
    fields = {field["name"].casefold() for field in table["columns"]}
    if any(
        item.name.casefold() not in fields
        or (item.table and item.table.casefold() != source.this.alias_or_name.casefold())
        for item in projections
    ):
        return None
    where = query.args.get("where")
    if where is not None and not (
        isinstance(where.this, exp.In) and where.this.args.get("query") is not None
        and isinstance(where.this.this, exp.Column)
    ):
        return None
    if query.args.get("order") or query.args.get("limit") or query.args.get("with"):
        return None
    number = match["number"].casefold()
    threshold = int(number) if number.isdecimal() else NUMBER_WORDS[number]
    comparison = COUNT_BOUNDS[match["bound"].casefold()](
        this=exp.Count(this=exp.Star()), expression=exp.Literal.number(threshold)
    )
    result = exp.select(*(item.copy() for item in query.expressions)).from_(source.this.copy())
    return result.group_by(*(item.copy() for item in projections)).having(comparison)



TOTAL_TOP = re.compile(r"\b(?:maximum|highest|largest|greatest)\s+total\b", re.I)
COUNT_CUE = re.compile(r"\b(?:how many|(?:the\s+)?number of)\b", re.I)


def review_aggregate(query, question, expected):
    if not isinstance(query, exp.Select):
        return None
    projections = [item.unalias() for item in query.expressions]
    if not projections or len(projections) != len(expected):
        return None
    if TOTAL_TOP.search(question) and not query.args.get("group") and not query.args.get("having"):
        order, limit = query.args.get("order"), query.args.get("limit")
        if order and len(order.expressions) == 1 and limit and limit.expression.name == "1":
            sort = order.expressions[0]
            positions = [
                index for index, value in enumerate(projections)
                if isinstance(value, exp.Column) and value == sort.this
                and re.match(r"^\s*sum\s*\(", expected[index], re.I)
            ]
            if sort.args.get("desc") and len(positions) == 1 and len(projections) >= 2:
                index = positions[0]
                groups = [value for i, value in enumerate(projections) if i != index]
                if all(isinstance(value, exp.Column) for value in groups):
                    revised = query.group_by(*(value.copy() for value in groups))
                    aggregate = exp.Sum(this=projections[index].copy())
                    projection = revised.expressions[index]
                    if isinstance(projection, exp.Alias):
                        projection.set("this", aggregate.copy())
                    else:
                        projection.replace(aggregate.copy())
                    revised.args["order"].expressions[0].set("this", aggregate)
                    return revised
    if COUNT_CUE.search(question) and query.args.get("group"):
        count_columns = [
            index for index, name in enumerate(expected)
            if re.fullmatch(r"\s*count\s*\(\s*\*\s*\)\s*", name, re.I)
            and isinstance(projections[index], exp.Column)
        ]
        if len(count_columns) == 1:
            revised = query.copy()
            projection = revised.expressions[count_columns[0]]
            aggregate = exp.Count(this=exp.Star())
            if isinstance(projection, exp.Alias):
                projection.set("this", aggregate)
            else:
                projection.replace(aggregate)
            return revised
    return None



SET_NEGATION = re.compile(r"\b(?:never|(?:do|does|did) not (?:have|play|broadcast|participate|receive))\b", re.I)
SET_INTERSECTION = re.compile(r"\bboth\b.+\band\b", re.I)
AMBIGUOUS_COLUMN = re.compile(r"\bambiguous column name: (\w+)", re.I)
NUMBERED_BOUND = re.compile(
    r"\b(at least|at most|more than|fewer than|exactly)\s+(\d+|one|two|three|four|five)\b",
    re.I,
)
ORDER_DIRECTION = re.compile(
    r"\b(ascending|descending)\s+order\b|\bfrom\s+(lowest|highest)\s+to\s+(lowest|highest)\b",
    re.I,
)
FREQUENCY = re.compile(
    r"\b(most|least)\s+(?:common|frequent(?:ly)?|often)\b", re.I
)
TOP_N = re.compile(r"\b(?:top|bottom)\s+([1-9][0-9]{0,2}|one|two|three|four|five)\b", re.I)
FREQUENCY_COUNT = re.compile(r"\b(most|least|fewest)\s+number of\b", re.I)
YEAR_BOUND = re.compile(r"\b(before|after)\s+((?:18|19|20)\d{2})\b", re.I)


def ranking_edits(query, question, expected, matched):
    if not isinstance(query, exp.Select) or query.args.get("offset"):
        return
    order, limit, group = (query.args.get(clause) for clause in ("order", "limit", "group"))
    limits = TOP_N.findall(question)
    if len(limits) == 1 and order:
        word = limits[0].casefold()
        count = int(word) if word.isdecimal() else NUMBER_WORDS[word]
        if not limit or limit.expression.name != str(count):
            yield query.limit(count)

    if matched or group or query.args.get("having") or (limit and limit.expression.name != "1"):
        return
    frequency = FREQUENCY.search(question) or FREQUENCY_COUNT.search(question)
    if not frequency or len(expected) != len(query.expressions):
        return
    projected = [item.unalias() for item in query.expressions]
    if not projected or not all(isinstance(item, exp.Column) for item in projected):
        return
    if any(
        field_name(re.sub(r"\b\w+\.", "", name)) not in projection_labels(item)
        for item, name in zip(query.expressions, expected)
    ):
        return
    count = exp.Count(this=exp.Star())
    descending = frequency[1].casefold() == "most"
    revised = query.group_by(*(item.copy() for item in projected))
    yield revised.order_by(exp.Ordered(this=count, desc=descending), append=False).limit(1)


def predicate_edits(query, question, matched):
    if not isinstance(query, exp.Select) or query.args.get("where") is None:
        return
    years = YEAR_BOUND.findall(question)
    if len(years) == 1:
        relation, year = years[0]
        operator = exp.LT if relation.casefold() == "before" else exp.GT
        inclusive = exp.LTE if operator is exp.LT else exp.GTE
        revised = query.copy()
        terms = [
            term for term in conjuncts(revised.args["where"].this)
            if type(term) is inclusive and isinstance(term.this, exp.Column)
            and "year" in field_name(term.this.name)
            and isinstance(term.expression, exp.Literal) and term.expression.name == year
        ]
        if len(terms) == 1:
            term = terms[0]
            term.replace(operator(this=term.this.copy(), expression=term.expression.copy()))
            yield revised

    if matched or not isinstance(query.args["where"].this, exp.And):
        return
    terms = conjuncts(query.args["where"].this)
    counts = [
        term for term in terms if type(term) in {*QUANTITIES, exp.EQ}
        and isinstance(term.this, exp.Count) and isinstance(term.expression, exp.Literal)
    ]
    if len(counts) != 1 or query.args.get("group") or query.args.get("having"):
        return
    if not NUMBERED_BOUND.search(question):
        return
    projected = [item.unalias() for item in query.expressions]
    if not projected or not all(isinstance(item, exp.Column) for item in projected):
        return
    condition = counts[0]
    filters = [term.copy() for term in terms if term is not condition]
    revised = query.copy()
    revised.set("where", exp.Where(this=exp.and_(*filters)))
    yield revised.group_by(*(item.copy() for item in projected)).having(condition.copy())


def review_question(query, question):
    if not isinstance(query, exp.Select):
        return
    bounds = list(NUMBERED_BOUND.finditer(question))
    if len(bounds) == 1:
        phrase, number = bounds[0].groups()
        number = number.casefold()
        value = int(number) if number.isdecimal() else NUMBER_WORDS[number]
        operator = COUNT_BOUNDS[phrase.casefold()]
        revised = query.copy()
        comparisons = [
            term
            for clause in ("where", "having")
            if revised.args.get(clause) is not None
            for term in conjuncts(revised.args[clause].this)
            if type(term) in {*QUANTITIES, exp.EQ}
            and isinstance(term.expression, exp.Literal)
            and term.expression.is_int
            and int(term.expression.this) == value
        ]
        if len(comparisons) == 1 and type(comparisons[0]) is not operator:
            term = comparisons[0]
            term.replace(operator(this=term.this.copy(), expression=term.expression.copy()))
            yield revised

    direction = ORDER_DIRECTION.search(question)
    order = query.args.get("order")
    if direction and order and len(order.expressions) == 1:
        requested = (direction[1] or direction[2]).casefold()
        descending = requested in {"descending", "highest"}
        if bool(order.expressions[0].args.get("desc")) != descending:
            revised = query.copy()
            revised.args["order"].expressions[0].set("desc", descending)
            yield revised


def frequency_repair(query, question):
    match = FREQUENCY.search(question)
    if not match or not isinstance(query, exp.Select):
        return None
    groups = query.args.get("group")
    limit = query.args.get("limit")
    if (
        groups is None or len(groups.expressions) != 1 or query.args.get("offset")
        or (limit and limit.expression.name != "1")
    ):
        return None
    descending = match[1].casefold() == "most"
    count = exp.Count(this=exp.Star())
    return query.order_by(exp.Ordered(this=count, desc=descending), append=False).limit(1)


def join_for_missing_column(query, message, tables):
    match = COLUMN_ERROR.search(message)
    if not isinstance(query, exp.Select) or not match or "." in match[1] or query.args.get("with"):
        return None
    name = match[1].casefold()
    source = query.args.get("from")
    if not source or not isinstance(source.this, exp.Table) or query.args.get("joins"):
        return None
    table = source.this
    current = tables.get(table.name.casefold())
    if current is None or any(field["name"].casefold() == name for field in current["columns"]):
        return None
    columns = [
        column for column in query.find_all(exp.Column)
        if not column.table and column.name.casefold() == name
        and column.find_ancestor(exp.Select) is query
    ]
    if not columns:
        return None
    choices = []
    for target in tables.values():
        if target is current:
            continue
        field = next((field["name"] for field in target["columns"] if field["name"].casefold() == name), None)
        if field is None:
            continue
        edges = {
            (fk["from"], fk["to"]) for fk in current["foreign_keys"]
            if fk["table"].casefold() == target["name"].casefold()
        } | {
            (fk["to"], fk["from"]) for fk in target["foreign_keys"]
            if fk["table"].casefold() == table.name.casefold()
        }
        choices.extend((target["name"], field, left, right) for left, right in edges)
    if len(choices) != 1:
        return None
    target, field, left, right = choices[0]
    revised = query.copy()
    source_fields = {field["name"].casefold() for field in current["columns"]}
    for column in list(revised.find_all(exp.Column)):
        if column.table or column.find_ancestor(exp.Select) is not revised:
            continue
        if column.name.casefold() == name:
            column.replace(exp.column(field, table=target, quoted=True))
        elif column.name.casefold() in source_fields:
            column.replace(exp.column(column.name, table=table.alias_or_name, quoted=True))
    return revised.join(
        exp.to_table(target, quoted=True),
        on=exp.EQ(
            this=exp.column(left, table=table.alias_or_name, quoted=True),
            expression=exp.column(right, table=target, quoted=True),
        ),
    )


def conjuncts(condition):
    if isinstance(condition, exp.And):
        return [*conjuncts(condition.this), *conjuncts(condition.expression)]
    return [condition]


def repair_negation(query, question):
    if not isinstance(query, exp.Select) or not SET_NEGATION.search(question):
        return None
    where, source = query.args.get("where"), query.args.get("from")
    joins = query.args.get("joins") or []
    if not where or not source or not isinstance(source.this, exp.Table) or len(joins) != 1:
        return None
    join = joins[0]
    if not isinstance(join.this, exp.Table) or not isinstance(join.args.get("on"), exp.EQ):
        return None
    if any(query.args.get(part) for part in ("group", "having", "order", "limit", "with")):
        return None
    left, right = source.this.alias_or_name.casefold(), join.this.alias_or_name.casefold()
    if {column.table.casefold() for column in join.args["on"].find_all(exp.Column)} != {left, right}:
        return None
    if any(column.table.casefold() != left for item in query.expressions for column in item.find_all(exp.Column)):
        return None
    predicates = conjuncts(where.this)
    for condition in predicates:
        original = condition.this if isinstance(condition, exp.Not) else condition
        if not isinstance(original.this, exp.Column) or original.this.table.casefold() != right:
            continue
        if isinstance(condition, exp.Not) and isinstance(original, exp.In) and (
            len(original.expressions) == 1 and isinstance(original.expressions[0], exp.Literal)
        ):
            bad = original.copy()
        elif type(condition) in {exp.NEQ, exp.LTE, exp.LT} and isinstance(condition.expression, exp.Literal):
            inverse = {exp.NEQ: exp.EQ, exp.LTE: exp.GT, exp.LT: exp.GTE}
            bad = inverse[type(condition)](this=condition.this.copy(), expression=condition.expression.copy())
        else:
            continue
        remaining = [item.copy() for item in predicates if item is not condition]
        blocked = exp.select("1").from_(join.this.copy()).where(
            exp.and_(join.args["on"].copy(), bad)
        )
        result = query.copy()
        if not any(column.table.casefold() == right for item in remaining for column in item.find_all(exp.Column)):
            result.set("joins", None)
        result.set("where", None)
        return result.where(*remaining, exp.Not(this=exp.Exists(this=blocked)), copy=False)
    return None


def repair_intersection(query, question):
    if not isinstance(query, exp.Select) or not SET_INTERSECTION.search(question):
        return None
    where = query.args.get("where")
    if not where or any(query.args.get(part) for part in ("group", "having", "order", "limit", "with")):
        return None
    terms = conjuncts(where.this)
    if len(terms) == 2 and terms[0] == terms[1] and isinstance(terms[0], exp.In):
        outer = terms[0]
        subquery = outer.args.get("query")
        if not isinstance(subquery, exp.Subquery) or not isinstance(subquery.this, exp.Select):
            return None
        condition = subquery.this.args.get("where")
        if not condition or not isinstance(condition.this, exp.In):
            return None
        values = condition.this.expressions
        if len(values) != 2 or values[0] == values[1] or not all(isinstance(x, exp.Literal) for x in values):
            return None
        sides = []
        for value in values:
            branch = outer.copy()
            branch.args["query"].this.set("where", exp.Where(this=exp.EQ(
                this=condition.this.this.copy(), expression=value.copy()
            )))
            sides.append(branch)
        result = query.copy()
        result.set("where", exp.Where(this=exp.and_(*sides)))
        return result
    if len(terms) != 1 or not isinstance(terms[0], exp.In):
        return None
    condition = terms[0]
    values = condition.expressions
    if not isinstance(condition.this, exp.Column) or len(values) != 2 or values[0] == values[1]:
        return None
    if not all(isinstance(value, exp.Literal) and str(value.this).casefold() in question.casefold() for value in values):
        return None
    if not all(isinstance(item.unalias(), exp.Column) for item in query.expressions):
        return None
    branches = [
        query.where(exp.EQ(this=condition.this.copy(), expression=value.copy()), append=False)
        for value in values
    ]
    return exp.Intersect(this=branches[0], expression=branches[1], distinct=True)


def qualify_ambiguous_column(query, name, schema):
    if not isinstance(query, exp.Select):
        return
    from_clause = query.args.get("from")
    tables = [from_clause.this] if from_clause else []
    tables.extend(join.this for join in query.args.get("joins", ()))
    choices = [
        table for table in tables if isinstance(table, exp.Table)
        and name.casefold() in schema.get(table.name.casefold(), ())
    ]
    if len(choices) < 2:
        return
    for table in choices:
        result = query.copy()
        columns = [
            column for column in result.find_all(exp.Column)
            if not column.table and column.name.casefold() == name.casefold()
            and column.find_ancestor(exp.Select) is result
        ]
        if columns:
            for column in columns:
                column.set("table", exp.to_identifier(table.alias_or_name, quoted=True))
            yield result


TEMPLATE_CLAUSES = ("expressions", "distinct", "where", "group", "having", "order", "limit")


def template_shape(query, clauses, bindings=None):
    """Copy selected clauses and bind their column names and literal values to slots."""
    if not isinstance(query, exp.Select) or any(query.args.get(k) for k in ("with", "offset", "qualify")):
        return None, {}
    if sum(1 for _ in query.find_all(exp.Select)) != 1:
        return None, {}
    learning_target = bindings is not None
    slots = {} if bindings is None else dict(bindings)
    shape = exp.select("1")
    for clause in clauses:
        value = query.args.get(clause)
        if value is not None:
            shape.set(clause, [item.copy() for item in value] if isinstance(value, list) else value.copy())
    for node in list(shape.walk()):
        if isinstance(node, exp.Alias):
            node.replace(node.this)
    for node in list(shape.walk()):
        if isinstance(node, exp.Column):
            identity = ("column", node.name.casefold())
        elif isinstance(node, exp.Literal) and node.parent is not shape:
            identity = ("text" if node.is_string else "number", node.this)
        else:
            continue
        if identity not in slots:
            if learning_target:
                if isinstance(node.parent, exp.Limit) and identity == ("number", "1"):
                    continue
                return None, {}
            slots[identity] = (f"slot_{identity[0]}_{len(slots)}", node.copy())
        name, original = slots[identity]
        if isinstance(node, exp.Column):
            if not learning_target and original.table.casefold() != node.table.casefold():
                return None, {}
            node.replace(exp.column(name))
        else:
            node.replace(exp.Placeholder(this=name))
    return shape, slots


def template_candidates(query, templates):
    for clauses, entries in templates.items():
        shape, slots = template_shape(query, clauses)
        if shape is None:
            continue
        replacements = {name: value for name, value in slots.values()}
        for target, changed, count in entries.get(key(shape), ()):
            revised = query.copy()
            target = target.copy()
            for node in list(target.find_all(exp.Column, exp.Placeholder)):
                node.replace(replacements[node.name].copy())
            for clause in changed:
                revised.set(clause, target.args.get(clause))
            yield count, revised


@lru_cache(maxsize=8)
def load_experiment(checkpoint):
    config = json.loads(checkpoint.read_text(encoding="utf-8"))
    templates = {}
    for item in config.get("templates", []):
        entries = templates.setdefault(tuple(item["context"]), {})
        entries.setdefault(item["before"], []).append(
            (parse(item["after"]), item["changed"], item["support"])
        )
    return frozenset(config["features"]), templates


class ExperimentAgent:
    def __init__(self, features, templates=None):
        self.features = features
        self.review_fallback = None
        self.v3_checks = set()
        self.v3_fallback = None
        self.v4_fallback = None
        self.v4_checked = []
        self.extra_rule_fallback = None
        self.extra_rule_checks = set()
        self.templates = templates
        self.template_fallback = None
        self.template_queue = ()

    def act(self, observation):
        if not self.templates:
            return self.act_extra_rules(observation)
        if self.template_fallback is not None:
            last = observation["history"][-1]
            if last["observation"]["matches_example"]:
                return {"tool": "submit", "sql": last["sql"]}
            if self.template_queue and observation["remaining"]:
                sql, *self.template_queue = self.template_queue
                return {"tool": "check", "sql": sql}
            return self.template_fallback

        action = self.act_extra_rules(observation)
        if action["tool"] != "submit" or not observation["remaining"]:
            return action
        checks = [event for event in observation["history"] if event["tool"] == "check"]
        if any(event["observation"]["matches_example"] for event in checks):
            return action
        seeds = [(event, parse(event["sql"])) for event in checks]
        tried = {key(query) for _, query in seeds if query is not None}
        ranked = []
        expected_count = len(observation["example"]["columns"])
        for index, (event, query) in enumerate(seeds):
            for support, candidate in template_candidates(query, self.templates):
                projections = candidate.expressions
                if len(projections) == expected_count or any(item.is_star for item in projections):
                    ranked.append((-support, not event["observation"]["ok"], index, key(candidate)))
        choices = list(dict.fromkeys(
            sql for _, _, _, sql in sorted(ranked) if sql not in tried and parse(sql) is not None
        ))
        if choices:
            sql, *self.template_queue = choices[:2]
            self.template_fallback = action
            return {"tool": "check", "sql": sql}
        return action

    def act_extra_rules(self, observation):
        action = self.extra_rule_fallback or self.act_v4(observation)
        active = self.features & {"ranking_rules", "predicate_rules"}
        if not active or action["tool"] != "submit":
            return action
        self.extra_rule_fallback = action
        checks = [event for event in observation["history"] if event["tool"] == "check"]
        for event in checks:
            if event["sql"] in self.extra_rule_checks and event["observation"]["matches_example"]:
                return {"tool": "submit", "sql": event["sql"]}
        base_checks = [event for event in checks if event["sql"] not in self.extra_rule_checks]
        matched = any(
            event["sql"] == action["sql"] and event["observation"]["matches_example"] for event in base_checks
        )
        if not observation["remaining"] or len(self.extra_rule_checks) >= (1 if matched else 2):
            return action
        seeds = [action["sql"]]
        if not matched:
            seeds.extend(event["sql"] for event in base_checks if event["sql"] != action["sql"])
        tried = {key(query) for event in checks if (query := parse(event["sql"])) is not None}
        question = observation["task"]["question"]
        for sql in seeds:
            query = parse(sql)
            candidates = []
            if "ranking_rules" in active:
                candidates.extend(ranking_edits(query, question, observation["example"]["columns"], matched))
            if "predicate_rules" in active:
                candidates.extend(predicate_edits(query, question, matched))
            for candidate in candidates:
                revised = key(candidate)
                if revised not in tried and parse(revised) is not None:
                    self.extra_rule_checks.add(revised)
                    return {"tool": "check", "sql": revised}
        return action

    def act_v4(self, observation):
        action = self.v4_fallback or self.act_v3(observation)
        if action["tool"] != "submit" or not observation["remaining"] and self.v4_fallback is None:
            return action
        if not self.features & {"review_match", "extend_search"}:
            return action
        self.v4_fallback = action
        history = observation["history"]
        checks = [event for event in history if event["tool"] == "check"]
        for event in checks:
            if event["sql"] in self.v4_checked and event["observation"]["matches_example"]:
                return {"tool": "submit", "sql": event["sql"]}
        remaining = observation["remaining"]
        if not remaining:
            return action

        question = observation["task"]["question"]
        original_checks = [event for event in checks if event["sql"] not in self.v4_checked]
        matched = any(event["observation"]["matches_example"] for event in original_checks)
        candidates = []
        if matched and "review_match" in self.features and not self.v4_checked:
            candidates.extend(review_question(parse(action["sql"]), question))
        if not matched and "extend_search" in self.features and len(self.v4_checked) < 2:
            schema = next((event["observation"] for event in history if event["tool"] == "schema"), None)
            errors = [
                (parse(event["sql"]), (event["observation"]["error"] or {}).get("message", ""))
                for event in original_checks
            ]
            if schema is None and remaining > 1 and any(COLUMN_ERROR.search(message) for _, message in errors):
                return {"tool": "schema"}
            if schema is not None:
                tables = {table["name"].casefold(): table for table in schema}
                candidates.extend(join_for_missing_column(query, message, tables) for query, message in errors)
            seeds = sorted(original_checks, key=lambda event: not event["observation"]["ok"])
            for event in seeds:
                query = parse(event["sql"])
                candidates.extend(review_question(query, question))
                candidates.append(frequency_repair(query, question))

        tried = {key(query) for event in checks if (query := parse(event["sql"])) is not None}
        for candidate in candidates:
            if candidate is None:
                continue
            sql = key(candidate)
            if sql not in tried and parse(sql) is not None:
                self.v4_checked.append(sql)
                return {"tool": "check", "sql": sql}
        return action

    def act_v3(self, observation):
        action = self.v3_fallback or self.original_action(observation)
        if action["tool"] != "submit":
            return action
        active = self.features & {"set_negation", "set_intersection", "ambiguous_column"}
        if not active:
            return action
        self.v3_fallback = action

        history = observation["history"]
        checks = [event for event in history if event["tool"] == "check"]
        original_checks = [event for event in checks if event["sql"] not in self.v3_checks]
        matching = next(
            (event["sql"] for event in checks if event["sql"] in self.v3_checks
             and event["observation"]["matches_example"]),
            None,
        )
        if matching is not None and (
            "keep_matched" not in self.features
            or not any(event["observation"]["matches_example"] for event in original_checks)
        ):
            return {"tool": "submit", "sql": matching}
        if matching is not None or not observation["remaining"]:
            return action

        tried = {key(query) for event in checks if (query := parse(event["sql"])) is not None}
        question = observation["task"]["question"]
        selected = next((event for event in original_checks if event["sql"] == action["sql"]), None)
        seeds = [selected] if selected and selected["observation"]["matches_example"] else original_checks
        candidates = []
        for event in seeds:
            query = parse(event["sql"])
            if "set_negation" in active:
                candidates.append(repair_negation(query, question))
            if "set_intersection" in active:
                candidates.append(repair_intersection(query, question))
        for candidate in candidates:
            if candidate is not None and key(candidate) not in tried:
                sql = key(candidate)
                self.v3_checks.add(sql)
                return {"tool": "check", "sql": sql}

        if "ambiguous_column" not in active or any(event["observation"]["matches_example"] for event in original_checks):
            return action
        ambiguous = [
            (event["sql"], match[1]) for event in original_checks
            if (match := AMBIGUOUS_COLUMN.search((event["observation"]["error"] or {}).get("message", "")))
        ]
        if not ambiguous:
            return action
        schema = next((event["observation"] for event in history if event["tool"] == "schema"), None)
        if schema is None:
            return {"tool": "schema"} if observation["remaining"] > 1 else action
        tables = {
            table["name"].casefold(): {field["name"].casefold() for field in table["columns"]}
            for table in schema
        }
        for sql, name in ambiguous:
            for candidate in qualify_ambiguous_column(parse(sql), name, tables):
                if key(candidate) not in tried:
                    sql = key(candidate)
                    self.v3_checks.add(sql)
                    return {"tool": "check", "sql": sql}
        return action

    def original_action(self, observation):
        history = observation["history"]
        if self.review_fallback is not None:
            checked = history[-1]
            sql = checked["sql"] if checked["observation"]["matches_example"] else self.review_fallback
            return {"tool": "submit", "sql": sql}

        action = self.repair(observation)
        if "semantic_review" not in self.features or action["tool"] != "submit" or not observation["remaining"]:
            return action
        checks = [event for event in history if event["tool"] == "check"]
        if not any(event["sql"] == action["sql"] and event["observation"]["matches_example"] for event in checks):
            return action
        candidate = review_aggregate(
            parse(action["sql"]), observation["task"]["question"], observation["example"]["columns"]
        )
        if candidate is None or any(
            (checked := parse(event["sql"])) is not None and key(checked) == key(candidate)
            for event in checks
        ):
            return action
        self.review_fallback = action["sql"]
        return {"tool": "check", "sql": key(candidate)}

    def repair(self, observation):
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

        if "schema_repair" in self.features:
            errors = [
                (parsed[event["sql"]], (event["observation"]["error"] or {}).get("message", ""))
                for event in checks
            ]
            needs_schema = GROUP_COUNT.search(question) or any(
                COLUMN_ERROR.search(message) for _, message in errors
            )
            if needs_schema and "schema" not in responses and remaining > 1:
                return {"tool": "schema"}
            tables = {item["name"].casefold(): item for item in responses.get("schema", ())}
            if tables:
                candidates = [repair_missing_column(query, message, tables) for query, message in errors]
                candidates.extend(repair_group_count(query, question, tables) for query in seeds)
                for candidate in candidates:
                    if candidate is not None and key(candidate) not in tried:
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
    features, templates = load_experiment(checkpoint)
    if not features <= FEATURES | {
        "schema_repair", "semantic_review", "set_negation", "set_intersection",
        "ambiguous_column", "keep_matched",
        "review_match", "extend_search",
        "ranking_rules", "predicate_rules",
    }:
        raise ValueError("Unknown repair experiment feature")
    return ExperimentAgent(features, templates)
