"""Score one alternative interpretation using training-only pair preferences."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re

from sqlglot import exp
from agents.ordered_trials.submission import features
from mp3_sql.sqlite_tool import validate_sql
from sql_repair.controller import sql_key


def tokens(text):
    text=re.sub(r"([a-z])([A-Z])",r"\1 \2",text).lower()
    return {s.rstrip("s") for s in re.findall(r"[a-z]+",text) if len(s)>2}


def signature(q):
    return tuple(tuple(v.sql(dialect="sqlite",normalize=True) for v in q.find_all(kind))
                 for kind in (exp.Order,exp.Where,exp.Join,exp.Group,exp.Having,exp.AggFunc,exp.Except,exp.Intersect))


def evidence(sql, question, expected, votes):
    q=validate_sql(sql)
    terms=tokens(question)
    order=q.args.get("order")
    sort_terms=tokens(" ".join(c.name for c in order.find_all(exp.Column))) if order else set()
    word=question.lower()
    later=bool(re.search(r"\b(latest|recent|newest|highest|largest|maximum|longest)\b",word))
    earlier=bool(re.search(r"\b(earliest|oldest|lowest|smallest|minimum|shortest)\b",word))
    agrees=0
    if order and order.expressions and later!=earlier:
        agrees=1 if bool(order.expressions[0].args.get("desc"))==later else -1
    table_terms=tokens(" ".join(t.name for t in q.find_all(exp.Table)))
    column_terms=tokens(" ".join(c.name for c in q.find_all(exp.Column)))
    joins=list(q.find_all(exp.Join))
    self_equal=any(isinstance(eq.this,exp.Column) and eq.this==eq.expression for eq in q.find_all(exp.EQ))
    aggregates=list(q.find_all(exp.AggFunc))
    projected=tokens(" ".join(x.sql() for x in q.selects))
    return features(sql,question,expected)+[
        votes.get(sql_key(sql),0)/4, len(terms&sort_terms)/max(1,len(sort_terms)), agrees,
        len(terms & table_terms)/max(1,len(table_terms)), len(terms & column_terms)/max(1,len(column_terms)),
        len(terms & projected)/max(1,len(projected)), min(len(joins),4)/4,
        int(self_equal), int(bool(aggregates) and bool(re.search(r"\b(count|number|total|average|sum|how many)\b",word))),
        int(bool(q.find(exp.Intersect)) and "both" in terms)
    ]


@lru_cache(maxsize=1)
def weights():
    return json.loads(Path(__file__).with_name("objection-weights.json").read_text())["weights"]


def matches(history):
    return {sql_key(e["sql"]):e["observation"]["matches_example"] for e in history if e["tool"]=="check"}


class Objection:
    def __init__(self,initial):
        self.initial=initial
        self.challenger=None

    def act(self,obs):
        checks=matches(obs["history"])
        action={"tool":"submit","sql":self.initial}
        if self.challenger is not None:
            if checks.get(sql_key(self.challenger)):
                action["sql"]=self.challenger
            return action
        hints=next((e["observation"] for e in obs["history"] if e["tool"]=="repair_hint"),None)
        if hints is None:
            return {"tool":"repair_hint"} if obs["remaining"]>=2 else action
        key=sql_key(self.initial)
        if not key:
            return action
        votes=Counter(sql_key(s) for s in hints)
        question=obs["task"]["question"]
        def value(sql):
            f=evidence(sql,question,obs["example"]["columns"],votes)
            return sum(w*x for w,x in zip(weights(),f))
        original=validate_sql(self.initial)
        prior=value(self.initial)
        alternatives={}
        for sql in hints+[e["sql"] for e in obs["history"] if e["tool"]=="check"]:
            k=sql_key(sql)
            if not k or k==key or k in alternatives or checks.get(k) is False:
                continue
            if signature(validate_sql(sql))==signature(original) and votes[k]<2:
                continue
            alternatives[k]=(value(sql),sql)
        if alternatives:
            score,sql=max(alternatives.values(),key=lambda item:item[0])
            if score>prior+0.15:
                if checks.get(sql_key(sql)):
                    action["sql"]=sql
                elif obs["remaining"]:
                    self.challenger=sql
                    return {"tool":"check","sql":sql}
        return action
