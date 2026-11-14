from agents.repair_experiments.submission import ExperimentAgent
from agents.qwen_sql_repair.fallback_submission import RULE_FEATURES
from sql_repair.controller import RepairAgent


def create_agent(checkpoint=None):
    return RepairAgent(None, ExperimentAgent(RULE_FEATURES))
