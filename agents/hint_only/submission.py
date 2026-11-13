"""Repair SQL using checked candidates from the course hint tool."""

from mp3_sql.sqlite_tool import validate_sql


def sql_key(sql):
    try:
        return validate_sql(sql).sql(dialect="sqlite", comments=False)
    except ValueError:
        return None


class HintOnlyAgent:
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

        fallback = next(
            (event["sql"] for event in checks if event["observation"]["ok"]), draft
        )
        if not remaining:
            return {"tool": "submit", "sql": fallback}

        hints = next(
            (event["observation"] for event in history if event["tool"] == "repair_hint"),
            None,
        )
        if hints is None:
            return {"tool": "repair_hint"}

        tried = {sql_key(event["sql"]) for event in checks}
        for candidate in hints:
            key = sql_key(candidate)
            if key is not None and key not in tried:
                return {"tool": "check", "sql": candidate}

        return {"tool": "submit", "sql": fallback}


def create_agent(checkpoint=None):
    if checkpoint is not None:
        raise ValueError("The hint-only agent does not use a checkpoint")
    return HintOnlyAgent()
