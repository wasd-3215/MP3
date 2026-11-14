import re

from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope


NAME_REQUEST = re.compile(r"\bnames?\b", re.I)
ID_REQUEST = re.compile(r"\b(?:ids?|identifiers?)\b", re.I)


def schema_columns(schema):
    return {
        table["name"].casefold(): {column["name"].casefold(): column["name"]
                                   for column in table["columns"]}
        for table in schema
    }


def name_projection(query, question, expected_columns):
    if not isinstance(query, exp.Select) or not NAME_REQUEST.search(question) or ID_REQUEST.search(question):
        return None
    if len(query.expressions) != len(expected_columns) or any(
        query.args.get(clause) for clause in ("group", "having", "order")
    ):
        return None
    positions = []
    for index, (projection, expected) in enumerate(zip(query.expressions, expected_columns)):
        value = projection.unalias()
        if (expected.rsplit(".", 1)[-1].casefold() == "name"
                and isinstance(value, exp.Column)
                and (value.name.casefold() == "id" or value.name.casefold().endswith("_id")
                     or value.name.endswith(("ID", "Id")))):
            positions.append(index)
    return positions[0] if len(positions) == 1 else None


def repair_name_projection(query, position, schema):
    scopes = traverse_scope(query)
    if len(scopes) != 1:
        return None
    columns = schema_columns(schema)
    sources = {}
    for alias, table in scopes[0].sources.items():
        if not isinstance(table, exp.Table) or table.name.casefold() not in columns:
            return None
        sources[alias.casefold()] = (alias, columns[table.name.casefold()])
    projected = query.expressions[position].unalias()

    def resolve(column):
        if not isinstance(column, exp.Column):
            return None
        name = column.name.casefold()
        owners = [alias for alias, (_, fields) in sources.items() if name in fields
                  and (not column.table or column.table.casefold() == alias)]
        return (owners[0], name) if len(owners) == 1 else None

    identity = resolve(projected)
    if identity is None:
        return None
    related = {identity[0]}
    for join in query.args.get("joins", ()):
        condition = join.args.get("on")
        terms = condition.flatten() if isinstance(condition, exp.And) else (condition,)
        for term in terms:
            if not isinstance(term, exp.EQ):
                continue
            left, right = resolve(term.this), resolve(term.expression)
            if left == identity and right is not None and right[1] == identity[1]:
                related.add(right[0])
            if right == identity and left is not None and left[1] == identity[1]:
                related.add(left[0])
    choices = [(alias, fields["name"]) for key, (alias, fields) in sources.items()
               if key in related and "name" in fields]
    if len(choices) != 1:
        return None
    alias, name = choices[0]
    revised = query.copy()
    revised.expressions[position].unalias().replace(exp.column(name, table=alias, quoted=True))
    return revised


def schema_error(query, schema):
    """Return a definite missing table or column. Leave ambiguous scopes to SQLite."""
    known = schema_columns(schema)
    scopes = traverse_scope(query)
    for scope in scopes:
        tables = {}
        for alias, source in scope.sources.items():
            if not isinstance(source, exp.Table) or not isinstance(source.this, exp.Identifier):
                continue
            if source.name.casefold() not in known:
                return f"Table {source.name} is absent from the schema."
            tables[alias.casefold()] = known[source.name.casefold()]
        plain_scope = len(scopes) == 1 and tables and len(tables) == len(scope.sources)
        aliases = {item.alias.casefold() for item in scope.expression.selects if item.alias}
        for column in scope.columns:
            name = column.name.casefold()
            if column.is_star or name in {"rowid", "_rowid_", "oid"}:
                continue
            fields = tables.get(column.table.casefold())
            if fields is not None and name not in fields:
                return f"Column {column.sql()} does not exist. Available columns: {', '.join(fields.values())}."
            if not plain_scope:
                continue
            if column.table and fields is None:
                return f"Unknown table or alias {column.table}. Available names: {', '.join(tables)}."
            if column.table:
                continue
            # SQLite can treat a double-quoted unresolved identifier as a string.
            if column.this.args.get("quoted") or name in aliases:
                continue
            if all(name not in available for available in tables.values()):
                return f"Column {column.name} is absent from the tables in this query."
    return None
