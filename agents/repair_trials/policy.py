from agents.repair_trials.objection import Objection


def step_for(stage, initial):
    if stage=="objection":
        return Objection(initial)
    if stage=="structure":
        from agents.repair_trials.structure import Structure
        return Structure(initial)
    if stage=="probe":
        from agents.repair_trials.probe import Probe
        return Probe(initial)
    raise ValueError(stage)
