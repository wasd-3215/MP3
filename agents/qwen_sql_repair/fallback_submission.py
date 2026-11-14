from functools import partial

from agents.repair_experiments.submission import ExperimentAgent
from sql_repair.controller import RepairAgent
from sql_repair.model import load_model


RULE_FEATURES = frozenset({
    "empty_review", "rules", "schema_repair", "semantic_review",
    "set_negation", "review_match", "extend_search",
})


def create_agent(checkpoint=None):
    return RepairAgent(partial(load_model, checkpoint), ExperimentAgent(RULE_FEATURES))
