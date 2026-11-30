"""Official inference entry point for the validation-selected sequence of policies."""
import json
from pathlib import Path

from agents.ordered_trials.feedback_selective import create_agent as baseline
from agents.repair_trials.policy import step_for


class Agent:
    def __init__(self,checkpoint):
        self.active=baseline(checkpoint)
        self.stages=iter(json.loads(Path(__file__).with_name("frozen.json").read_text())["stages"])

    def act(self,obs):
        while True:
            action=self.active.act(obs)
            if action["tool"]!="submit":
                return action
            stage=next(self.stages,None)
            if stage is None:
                return action
            self.active=step_for(stage,action["sql"])


def create_agent(checkpoint=None):
    return Agent(checkpoint)
