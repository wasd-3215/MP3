"""Generate verifiable repairs from foreign keys, question wording, and SQL operators."""
from collections import defaultdict, deque
import re

from sqlglot import exp
from agents.repair_experiments.submission import parse, repair_intersection, repair_negation
from agents.repair_trials.objection import matches, tokens
from sql_repair.controller import sql_key


def column(name, owner):
    return exp.column(name, table=owner, quoted=True)


def flat_tables(q):
    source = q.args.get("from")
    if not source or not isinstance(source.this, exp.Table):
        return []
    joins = q.args.get("joins") or []
    if any(not isinstance(j.this, exp.Table) for j in joins):
        return []
    return [source.this] + [j.this for j in joins]


def graph(schema):
    edges = defaultdict(list)
    for t in schema:
        for fk in t["foreign_keys"]:
            a, b = t["name"].lower(), fk["table"].lower()
            if fk["from"] and fk["to"]:
                edges[a].append((b, fk["from"], fk["to"]))
                edges[b].append((a, fk["to"], fk["from"]))
    return edges


def paths(edges, start, target, blocked):
    todo = deque([(start, [], {start})])
    shortest = 4
    while todo:
        name, path, seen = todo.popleft()
        if len(path) >= min(shortest, 3):
            continue
        for nxt, left, right in edges[name]:
            if nxt in seen or nxt in blocked:
                continue
            updated = path + [(nxt, left, right)]
            if nxt == target:
                shortest = len(updated)
                yield updated
            else:
                todo.append((nxt, updated, seen | {nxt}))


def join_repairs(q, tables, schema):
    edges = graph(schema)
    for i, j in enumerate(q.args.get("joins") or []):
        eq = j.args.get("on")
        if j.args.get("side") or not isinstance(eq, exp.EQ):
            continue
        if not all(isinstance(c,exp.Column) and c.table for c in (eq.this,eq.expression)):
            continue
        target = tables[i+1]
        left, right = eq.this, eq.expression
        if left.table.lower() == target.alias_or_name.lower():
            left, right = right, left
        if right.table.lower() != target.alias_or_name.lower():
            continue
        src = next((t for t in tables[:i+1] if t.alias_or_name.lower()==left.table.lower()),None)
        if not src or src.name.lower()==target.name.lower():
            continue
        blocked = {t.name.lower() for t in tables} - {src.name.lower(),target.name.lower()}
        options = list(paths(edges,src.name.lower(),target.name.lower(),blocked))
        if any(len(p)==1 and (p[0][1].lower(),p[0][2].lower())==(left.name.lower(),right.name.lower()) for p in options):
            continue
        for path in options[:2]:
            owner = src.alias_or_name
            inserts = []
            for dest, a, b in path:
                end = target.copy() if dest == target.name.lower() else exp.Table(this=exp.to_identifier(dest,quoted=True))
                inserts.append(exp.Join(this=end,on=column(a,owner).eq(column(b,end.alias_or_name))))
                owner = end.alias_or_name
            result = q.copy()
            joins = result.args["joins"]
            result.set("joins", joins[:i]+inserts+joins[i+1:])
            yield result


def field_options(tables,schema):
    aliases = {t.name.lower():t.alias_or_name for t in tables}
    return [(t,aliases[t["name"].lower()],col) for t in schema if t["name"].lower() in aliases
            for col in t["columns"]]


def order_repairs(q,fields,question):
    order=q.args.get("order")
    if not order or not order.expressions:
        return
    phrase=re.search(r"\b(?:ordered?|sorted?|sort|ordering|sorting|ranked)\s+by\s+(?:the(?:ir)?\s+)?([^.,;?]{1,55})",question,re.I)
    alphabet="alphabet" in question.lower()
    if not phrase and not alphabet:
        return
    words=tokens(phrase[1] if phrase else "")
    if alphabet:
        words.update(("name","title"))
    cur=order.expressions[0].this
    if not isinstance(cur,exp.Column):
        return
    def score(name):
        return len(words & tokens(name)) + int(alphabet and name.lower() in ("name","title"))
    ranked=sorted(fields,key=lambda x:-score(x[2]["name"]))
    for _,alias,c in ranked[:2]:
        if score(c["name"])<=score(cur.name):
            break
        result=q.copy()
        result.args["order"].expressions[0].set("this",column(c["name"],alias))
        yield result


def average_repairs(q,fields,question):
    cue=re.search(r"\b(above|below|higher|lower|more|less|greater|older|younger|longer|shorter|exceed\w*)\b.{0,24}\baverage\b",question,re.I)
    if not cue or q.find(exp.Avg) or q.args.get("group"):
        return
    terms=tokens(question)
    if terms & {"older","younger"}:
        terms.add("age")
    best=[]
    for table,alias,c in fields:
        if not re.search("INT|REAL|NUM|DEC|FLOAT|DOUBLE",c["type"],re.I) or not terms & tokens(c["name"]):
            continue
        if c["pk"] or re.search(r"(?:_id|ID)$",c["name"]):
            continue
        best.append((table,alias,c))
    for t,alias,c in best[:2]:
        avg=exp.select(exp.Avg(this=exp.column(c["name"],quoted=True))).from_(exp.Table(this=exp.to_identifier(t["name"],quoted=True)))
        op=exp.LT if cue[1].lower() in {"below","lower","less","younger","shorter"} else exp.GT
        condition=op(this=column(c["name"],alias),expression=avg.subquery())
        revised=q.copy()
        old=revised.args.get("where")
        if old and isinstance(old.this, (exp.GT,exp.GTE,exp.LT,exp.LTE)) and isinstance(old.this.this,exp.Column) and old.this.this.name.casefold()==c["name"].casefold():
            revised.set("where",None)
        yield revised.where(condition)


def projection_repairs(q, tables, schema, expected):
    if len(expected)!=len(q.expressions):
        return
    edges=graph(schema)
    existing={t.name.lower() for t in tables}
    for i,(label,item) in enumerate(zip(expected,q.expressions)):
        value=item.unalias()
        normalize=lambda s: re.sub(r"[^a-z0-9]","",s.casefold())
        if not isinstance(value,exp.Column) or normalize(value.name)==normalize(label):
            continue
        if not re.fullmatch(r"[\w ]+",label) or item.alias and normalize(item.alias)==normalize(label):
            continue
        for target in schema:
            names=[c["name"] for c in target["columns"] if normalize(c["name"])==normalize(label)]
            if not names:
                continue
            dest=target["name"].lower()
            routes=[(t,[]) for t in tables if t.name.lower()==dest]
            if not routes:
                for t in tables:
                    routes.extend((t,p) for p in paths(edges,t.name.lower(),dest,existing-{t.name.lower()}))
            for start,path in sorted(routes,key=lambda r:len(r[1]))[:1]:
                result=q.copy()
                owner=start.alias_or_name
                for nxt,a,b in path:
                    result=result.join(exp.Table(this=exp.to_identifier(nxt,quoted=True)),
                                       on=column(a,owner).eq(column(b,nxt)))
                    owner=nxt
                expressions=list(result.expressions)
                expressions[i]=column(names[0],owner)
                result.set("expressions",expressions)
                yield result


def proposals(q,question,schema,expected=()):
    if not isinstance(q,exp.Select):
        return
    for repair in (repair_negation,repair_intersection):
        revised=repair(q,question)
        if revised is not None:
            yield revised
    tables=flat_tables(q)
    if not tables:
        return
    fields=field_options(tables,schema)
    yield from projection_repairs(q,tables,schema,expected)
    yield from order_repairs(q,fields,question)
    yield from average_repairs(q,fields,question)
    yield from join_repairs(q,tables,schema)


class Structure:
    def __init__(self,initial):
        self.initial=initial
        self.pending=None
        self.attempts=0

    def act(self,obs):
        history=obs["history"]
        checks=matches(history)
        submit={"tool":"submit","sql":self.initial}
        if self.pending and checks.get(sql_key(self.pending)):
            return {"tool":"submit","sql":self.pending}
        if self.attempts>=2:
            return submit
        q=parse(self.initial)
        if not isinstance(q,exp.Select):
            return submit
        question=obs["task"]["question"]
        schema=next((e["observation"] for e in history if e["tool"]=="schema"),None)
        expected=obs["example"]["columns"]
        mismatch=len(q.expressions)==len(expected) and any(
            isinstance(e.unalias(),exp.Column) and e.output_name.casefold()!=str(c).casefold()
            for e,c in zip(q.expressions,expected))
        signal=q.args.get("joins") or q.args.get("order") or mismatch or "average" in question.lower()
        if schema is None and signal and obs["remaining"]>=2:
            return {"tool":"schema"}
        sources=[q]
        if not checks.get(sql_key(self.initial)):
            hints=next((e["observation"] for e in history if e["tool"]=="repair_hint"),[])
            sources.extend(parse(s) for s in dict.fromkeys(hints))
        for source in sources:
            for revised in proposals(source,question,schema or [],expected):
                sql=revised.sql(dialect="sqlite",comments=False)
                key=sql_key(sql)
                if not key or key==sql_key(self.initial):
                    continue
                if checks.get(key):
                    return {"tool":"submit","sql":sql}
                if key not in checks and obs["remaining"]:
                    self.pending=sql
                    self.attempts+=1
                    return {"tool":"check","sql":sql}
        return submit
