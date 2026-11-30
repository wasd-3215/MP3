from agents.ordered_trials.feedback_selector import FeedbackSelector


def create_agent(checkpoint=None):
    return FeedbackSelector(checkpoint, prune=True)
