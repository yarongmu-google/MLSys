from evaluator import Evaluator


def default(problem, cap, seed):
    with Evaluator(problem) as evaluator:
        schedule = evaluator.baseline()["schedule"]
    schedule.pop("subgraph_latencies", None)
    return dict(schedule=schedule, calls=1)


METHODS = dict(default=default)
