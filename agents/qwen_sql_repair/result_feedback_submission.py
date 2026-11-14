from functools import partial
from pathlib import Path

from agents.qwen_sql_repair.fallback_submission import RULE_FEATURES
from agents.repair_experiments.submission import ExperimentAgent
from sql_repair.controller import RepairAgent
from sql_repair.model import load_model
from sql_repair.result_feedback import result_feedback_messages


class ResultFeedbackAgent(RepairAgent):
    build_messages = staticmethod(result_feedback_messages)
    model_attempt_limit = 4


def create_agent(checkpoint=None):
    config = checkpoint if checkpoint is not None else Path(__file__).with_name("result-feedback-model.json")
    return ResultFeedbackAgent(partial(load_model, config), ExperimentAgent(RULE_FEATURES))
