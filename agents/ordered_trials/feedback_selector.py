"""Apply the train-fitted selector after the offline feedback controller finishes."""
from pathlib import Path

from agents.ordered_trials.selector import ranker
from agents.ordered_trials.submission import features, next_hint
from agents.qwen_sql_repair.feedback_submission import create_agent as feedback_agent
from sql_repair.controller import sql_key


class FeedbackSelector:
    def __init__(self, checkpoint, prune):
        config = checkpoint or Path(__file__).resolve().parents[1] / "qwen_sql_repair" / "result-feedback-model.json"
        self.base = feedback_agent(config)
        self.prune = prune
        self.initial = None
        self.scores = {}

    def value(self, sql, obs):
        if sql not in self.scores:
            f = features(sql, obs["task"]["question"], obs["example"]["columns"])
            self.scores[sql] = sum(a*b for a, b in zip(f, ranker()["weights"]))
        return self.scores[sql]

    def act(self, obs):
        if self.initial is None:
            action = self.base.act(obs)
            if action["tool"] != "submit":
                return action
            self.initial = action["sql"]

        checks = [e for e in obs["history"] if e["tool"] == "check"]
        matches = [e["sql"] for e in checks if e["observation"]["matches_example"]]
        chosen = self.initial
        if matches:
            incumbent = self.initial if self.initial in matches else matches[0]
            threshold = self.value(incumbent, obs) + ranker()["margin"]
            best = max(matches, key=lambda s: self.value(s, obs))
            chosen = best if self.value(best, obs) > threshold else incumbent
            threshold = max(threshold, self.value(chosen, obs))

        if obs["remaining"]:
            hints = next((e["observation"] for e in obs["history"] if e["tool"] == "repair_hint"), None)
            if hints is None:
                if obs["remaining"] >= 2:
                    return {"tool": "repair_hint"}
            elif self.prune and matches:
                seen = {sql_key(e["sql"]) for e in checks}
                candidates = []
                for candidate in hints:
                    key = sql_key(candidate)
                    if key and key not in seen:
                        seen.add(key)
                        value = self.value(candidate, obs)
                        if value > threshold:
                            candidates.append((value, candidate))
                if candidates:
                    return {"tool": "check", "sql": max(candidates, key=lambda c:c[0])[1]}
            else:
                more = next_hint(obs)
                if more:
                    return more
        return {"tool":"submit","sql":chosen}


def create_agent(checkpoint=None):
    return FeedbackSelector(checkpoint, prune=False)
