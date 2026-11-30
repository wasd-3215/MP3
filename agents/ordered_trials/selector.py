from functools import lru_cache
import json
from pathlib import Path

from agents.ordered_trials.submission import TrialAgent


@lru_cache(maxsize=1)
def ranker():
    return json.loads(Path(__file__).with_name("ranker.json").read_text(encoding="utf-8"))


def create_agent(checkpoint=None):
    return TrialAgent(checkpoint, ranker())
