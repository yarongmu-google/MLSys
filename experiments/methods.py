from functools import lru_cache

from evaluator import Evaluator
from scheduling import CountedEvaluator
from scheduling.beam import beam_search
from scheduling.greedy import greedy as greedy_pass
from scheduling.random_search import random_search, upper_bound as upper_bound_search

UNCAPPED = 10**12


def _plain(schedule):
    schedule = dict(schedule)
    schedule.pop("subgraph_latencies", None)
    return schedule


def default(problem, cap, seed):
    with Evaluator(problem) as evaluator:
        schedule = evaluator.baseline()["schedule"]
    return dict(schedule=_plain(schedule), calls=1)


def greedy(problem, cap, seed, shortlist=3, allowed=None):
    """M2: one bounded greedy pass over the shared moves (scheduling/greedy.py). Deterministic, so seed is unused."""
    with Evaluator(problem) as evaluator:
        result = greedy_pass(problem, CountedEvaluator(evaluator, cap), shortlist=shortlist, allowed=allowed)
    return dict(schedule=_plain(result["schedule"]), calls=result["calls"])


def random(problem, cap, seed, check="step", keep=1, retile=1, fuse=1):
    """M1: seeded random rollouts over the shared moves (scheduling/random_search.py), best valid wins."""
    with Evaluator(problem) as evaluator:
        result = random_search(problem, CountedEvaluator(evaluator, cap), seed=seed, check=check,
                               keep=keep, retile=retile, fuse=fuse)
    return dict(schedule=_plain(result["schedule"]), calls=result["calls"])


def upper_bound(problem, cap, seed, multiplier=10, epsilon=0.1):
    """Reference ceiling, not a competing method: greedy at every shortlist plus mutation search,
    with `multiplier` x the common cap. Its calls exceed the cap by design."""
    with Evaluator(problem) as evaluator:
        result = upper_bound_search(problem, CountedEvaluator(evaluator, multiplier * cap), seed=seed,
                                    epsilon=epsilon)
    return dict(schedule=_plain(result["schedule"]), calls=result["calls"])


@lru_cache(maxsize=None)
def _policy(run):
    from rl_scheduler import load          # torch lives in the optional `rl` dependency group
    return load(run)


def rl(problem, cap, seed, run="m4merge-seed{seed}", safe=True):
    """M4: the frozen policy trained with this seed (docs/results/m4/runs), argmax, one pass."""
    from rl_scheduler import schedule
    result = schedule(problem, _policy(run.format(seed=seed)), safe=safe, cap=cap)
    return dict(schedule=_plain(result["schedule"]), calls=result["calls"])


def beam(problem, cap, seed, uncapped=False, **settings):
    """M5: the Track A winner's beam search, ported (scheduling/beam.py, #24). Deterministic, so seed is unused.

    settings: beam_width and candidate_limit (the two knobs tuned under the cap;
    omitted = their original size-dependent values), or any other original
    setting by name. uncapped=True ignores the cap: the reference row only.
    """
    with Evaluator(problem) as evaluator:
        result = beam_search(problem, CountedEvaluator(evaluator, UNCAPPED if uncapped else cap), **settings)
    return dict(schedule=_plain(result["schedule"]), calls=result["calls"])


METHODS = dict(default=default, random=random, greedy=greedy, rl=rl, beam=beam, upper_bound=upper_bound)
