from sql_repair.controller import RepairAgent
from sql_repair.model import load_model


def create_agent(checkpoint=None):
    if checkpoint is not None:
        raise ValueError("Use the bundled model configuration and omit --checkpoint")
    return RepairAgent(load_model())
