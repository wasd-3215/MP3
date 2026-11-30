from functools import partial
from pathlib import Path

from agents.qwen_sql_repair.fallback_submission import RULE_FEATURES
from agents.repair_experiments.submission import ExperimentAgent
from sql_repair.controller import RepairAgent
from sql_repair.model import load_model


def create_agent(checkpoint=None):
    config = checkpoint or Path(__file__).with_name("model.json")
    agent = RepairAgent(partial(load_model, config), ExperimentAgent(RULE_FEATURES))
    agent.model_attempt_limit = 1
    return agent
