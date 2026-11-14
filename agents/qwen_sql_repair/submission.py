from functools import partial

from sql_repair.controller import RepairAgent
from sql_repair.model import load_model


def create_agent(checkpoint=None):
    return RepairAgent(partial(load_model, checkpoint))
