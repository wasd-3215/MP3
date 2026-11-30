"""Ordered hint search, optionally followed by pairwise scoring of public matches."""
import re

from sqlglot import exp
from agents.distill_d.submission import create_agent as original_agent
from agents.repair_experiments.submission import ExperimentAgent, field_name, projection_labels
from sql_repair.controller import sql_key
from mp3_sql.sqlite_tool import validate_sql


def features(sql, question, expected):
    q = validate_sql(sql)
    words = question.lower()
    projections = q.selects
    labels = [projection_labels(p) for p in projections]
    expected_labels = [field_name(c.split(".")[-1]) for c in expected]
    grouped = q.find(exp.Group) is not None
    negated = bool(q.find(exp.Not, exp.Except, exp.NEQ, exp.Is))
    ordered = q.find(exp.Order) is not None
    literals = {v.name.lower() for v in q.find_all(exp.Literal) if v.is_string}
    return [
        int(len(projections) == len(expected)),
        sum(k in group for k, group in zip(expected_labels, labels)) / max(1, len(expected)),
        int(bool(re.search(r"\b(never|without|not)\b", words))) * int(negated),
        int(bool(re.search(r"\b(top|highest|lowest|sorted|descending|ascending)\b", words))) * int(ordered),
        int(bool(re.search(r"\b(each|per)\b", words))) * int(grouped),
        sum(v in words for v in literals) / max(1, len(literals)),
        int("distinct" in words and q.find(exp.Distinct) is not None),
        int(q.find(exp.Join) is not None), int(grouped),
    ]


def next_hint(obs):
    hints = next((e["observation"] for e in obs["history"] if e["tool"] == "repair_hint"), None)
    if hints is None:
        return {"tool": "repair_hint"}
    tried = {sql_key(e["sql"]) for e in obs["history"] if e["tool"] == "check"}
    ranked = []
    for sql in hints:
        key = sql_key(sql)
        if key and key not in tried:
            tried.add(key)
            f = features(sql, obs["task"]["question"], obs["example"]["columns"])
            ranked.append((2*f[0] + sum(f[1:7]), sql))
    if ranked:
        return {"tool": "check", "sql": max(ranked, key=lambda p:p[0])[1]}
    return None


class HintRules(ExperimentAgent):
    def repair(self, obs):
        checks = [e for e in obs["history"] if e["tool"] == "check"]
        if checks and self.actual_remaining and not any(e["observation"]["matches_example"] for e in checks):
            action = next_hint(obs)
            if action:
                return action
        return super().repair(obs)


class TrialAgent:
    def __init__(self, checkpoint=None, ranker=None):
        self.base = original_agent(checkpoint)
        self.base.preliminary = HintRules(self.base.preliminary.features)
        self.ranker = ranker
        self.initial = None

    def act(self, obs):
        if self.initial is None:
            self.base.preliminary.actual_remaining = obs["remaining"]
            action = self.base.act(obs)
            if action["tool"] != "submit":
                return action
            self.initial = action["sql"]
        if obs["remaining"]:
            more = next_hint(obs)
            if more:
                return more
        matches = [e["sql"] for e in obs["history"] if e["tool"] == "check" and e["observation"]["matches_example"]]
        sql = self.initial
        if matches:
            sql = sql if sql in matches else matches[0]
            if self.ranker:
                def value(s):
                    f = features(s, obs["task"]["question"], obs["example"]["columns"])
                    return sum(a*b for a,b in zip(f,self.ranker["weights"]))
                best = max(matches, key=value)
                if value(best) > value(sql) + self.ranker["margin"]:
                    sql = best
        return {"tool":"submit","sql":sql}


def create_agent(checkpoint=None):
    return TrialAgent(checkpoint)
