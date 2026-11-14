from functools import partial

from agents.repair_experiments.submission import ExperimentAgent
from agents.qwen_sql_repair.fallback_submission import RULE_FEATURES
from sql_repair.controller import RepairAgent
from sql_repair.feedback_prompt import feedback_messages
from sql_repair.model import load_model


class FeedbackRepairAgent(RepairAgent):
    build_messages = staticmethod(feedback_messages)
    model_attempt_limit = 4


def create_agent(checkpoint=None):
    return FeedbackRepairAgent(partial(load_model, checkpoint), ExperimentAgent(RULE_FEATURES))
