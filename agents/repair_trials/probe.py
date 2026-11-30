"""Use a bounded public-data observation to choose between competing repairs."""
import re
from sqlglot import exp, parse_one
from agents.repair_experiments.submission import parse
from agents.repair_trials.objection import matches, tokens
from agents.repair_trials.structure import column, flat_tables, field_options
from sql_repair.controller import sql_key


def duration(q,question,tables,schema):
    duration_words=r"\b(\d+(?:\.\d+)?)\s*(seconds?|minutes?|hours?)\b"
    requirement=re.search(duration_words,question,re.I)
    if not requirement:
        return
    seconds=float(requirement[1])*{"s":1,"m":60,"h":3600}[requirement[2][0].lower()]
    for cmp in q.find_all(exp.Binary):
        if not isinstance(cmp,(exp.LT,exp.GT,exp.GTE,exp.LTE,exp.EQ)):
            continue
        c=cmp.this
        if not isinstance(c,exp.Column) or not isinstance(cmp.expression,exp.Literal):
            continue
        fields=[(t,a,f) for t,a,f in field_options(tables,schema)
                if f["name"].lower()==c.name.lower() and (not c.table or a.lower()==c.table.lower())]
        if len(fields)!=1:
            continue
        t,a,f=fields[0]
        if not re.search("duration|length|time|second|minute|hour",c.name,re.I):
            continue
        name=exp.to_identifier(f["name"],quoted=True).sql()
        table=exp.to_identifier(t["name"],quoted=True).sql()
        sample=f"SELECT DISTINCT {name} FROM {table} WHERE {name} IS NOT NULL LIMIT 8"
        def interpret(rows,cmp=cmp,c=c,seconds=seconds):
            values=[r[0] for r in rows if r and r[0] is not None]
            if not values:
                return
            expr=column(c.name,c.table).sql() if c.table else exp.column(c.name,quoted=True).sql()
            if all(isinstance(v,str) and re.fullmatch(r"\d+:[0-5]\d(?::[0-5]\d)?",v) for v in values):
                # Parse both M:SS and H:MM:SS, including mixed formats within one column.
                tail=f"SUBSTR({expr}, INSTR({expr}, ':') + 1)"
                head=f"CAST(SUBSTR({expr}, 1, INSTR({expr}, ':') - 1) AS INTEGER)"
                p=f"INSTR({tail}, ':')"
                lhs=f"CASE WHEN {p} > 0 THEN {head}*3600 + CAST(SUBSTR({tail},1,{p}-1) AS INTEGER)*60 + CAST(SUBSTR({tail},{p}+1) AS INTEGER) ELSE {head}*60 + CAST({tail} AS INTEGER) END"
                normalized=parse_one(lhs,read="sqlite")
                value=seconds
            elif all(isinstance(v,(int,float)) for v in values):
                unit=re.search(r"(milli.?sec|second|minute|hour)",c.name,re.I)
                if not unit:
                    return
                value=seconds*{"milli":1000,"secon":1,"minut":1/60,"hour":1/3600}[unit[0].lower()[:5]]
                normalized=c.copy()
            else:
                return
            updated=type(cmp)(this=normalized,expression=exp.Literal.number(value))
            return q.transform(lambda n: updated if n==cmp else n)
        yield sample,interpret


def fanout(q,question,tables,schema):
    counts=list(q.find_all(exp.Count))
    if len(counts)!=1 or len(tables)<2 or q.find(exp.Subquery) or q.args.get("with"):
        return
    count=counts[0]
    if not isinstance(count.this,(exp.Star,exp.Column)) or count.find_ancestor(exp.Select) is not q:
        return
    subject=re.search(r"\b(?:how many|number of|count of|count the|total number of)\s+(?:distinct\s+|unique\s+|different\s+)?([\w-]+(?:\s+(?:members|records|entries))?)",question,re.I)
    if not subject:
        return
    nouns=tokens(subject[1])
    eligible=[(t,a,f) for t,a,f in field_options(tables,schema) if f["pk"]
              and sum(bool(c["pk"]) for c in t["columns"])==1 and nouns & tokens(t["name"])]
    if len(eligible)!=1:
        return
    t,alias,f=eligible[0]
    pk=column(f["name"],alias)
    if isinstance(count.this,exp.Column) and count.this.name.lower()!=f["name"].lower():
        return
    distinct=exp.Count(this=exp.Distinct(expressions=[pk]))
    scan=q.copy()
    for key in ("group","having","order","limit","offset","distinct"):
        scan.set(key,None)
    # The cap bounds result processing. Materialize duplicate entity IDs before counting.
    scan.set("expressions",[exp.alias_(pk.copy(),"entity_key")])
    scan=scan.limit(1000)
    sample=exp.select("COUNT(*)","COUNT(DISTINCT entity_key)").from_(scan.subquery("membership"))
    def interpret(rows):
        if len(rows)==1 and len(rows[0])==2 and rows[0][0]>rows[0][1]>0:
            return q.transform(lambda n: distinct.copy() if n==count else n)
    yield sample.sql(dialect="sqlite"),interpret


class Probe:
    def __init__(self,initial):
        self.initial=initial
        self.executed=False
        self.interpret=None
        self.pending=None

    def act(self,obs):
        submit={"tool":"submit","sql":self.initial}
        history=obs["history"]
        checks=matches(history)
        if self.pending:
            if checks.get(sql_key(self.pending)):
                submit["sql"]=self.pending
            return submit
        if self.executed:
            event=history[-1]["observation"]
            revised=self.interpret(event["rows"]) if event["ok"] else None
            if revised is None:
                return submit
            sql=revised.sql(dialect="sqlite",comments=False)
            k=sql_key(sql)
            if not k or k==sql_key(self.initial):
                return submit
            if checks.get(k):
                submit["sql"]=sql
            elif k not in checks and obs["remaining"]:
                self.pending=sql
                return {"tool":"check","sql":sql}
            return submit
        if obs["remaining"]<2:
            return submit
        q=parse(self.initial)
        if not isinstance(q,exp.Select):
            return submit
        question=obs["task"]["question"]
        timed=bool(re.search(r"\d\s*(?:seconds?|minutes?|hours?)\b",question,re.I))
        tables=flat_tables(q)
        counting=bool(len(tables)>1 and q.find(exp.Count) and re.search("how many|number of|count",question,re.I))
        if not (timed or counting):
            return submit
        schema=next((e["observation"] for e in history if e["tool"]=="schema"),None)
        if schema is None:
            return {"tool":"schema"} if obs["remaining"]>=3 else submit
        seen={e["sql"] for e in history if e["tool"]=="execute"}
        for proposals in (duration,fanout):
            for sql,interpret in proposals(q,question,tables,schema):
                if sql not in seen:
                    self.executed=True
                    self.interpret=interpret
                    return {"tool":"execute","sql":sql}
        return submit
