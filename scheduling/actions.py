"""Shared scheduling moves for every method (random search, greedy, RL).

A *state* is a valid schedule in the evaluator's own format plus a cursor that
points at the group being decided. Groups are decided left to right in
topological order. Three moves exist:

    KEEP       leave the current group alone, move the cursor forward
    RETILE(t)  give the current group tile t from the catalog, move forward
    FUSE(t)    merge the current group with the next one, give it tile t,
               and keep the cursor on the merged group so it can fuse again

Applying a move never calls the evaluator. Only cheap structural checks run
here; real validity and latency come from scoring the resulting schedule
through the shared, counted evaluator. If a scored move turns out invalid,
callers keep the previous state.

Fixed rules (every method must follow them; see check_rules):
  1. Topological order: reading the groups left to right lists every op
     exactly once, in the evaluator's topological order. So groups are
     adjacent runs of that order: no reordering, no recomputation.
  2. Raster traversal: traversal_orders is omitted or all None.
  3. Empty retention: tensors_to_retain is [] for every group.
  4. Shared tiles: each tile is a catalog tile for its group, or the
     baseline tile of an untouched single-op group.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

from evaluator.problem import validate

KEEP, RETILE, FUSE = "keep", "retile", "fuse"

# Shared tile catalog: fractions of the native tile (w, h, k), resolved per
# group by tile_for. Chosen greedily from all 27 combinations of 1, 1/2, 1/4
# to minimize latency regret on 80 synthetic *train* graphs (seed 4930, every
# 10th graph): mean regret ~0%, worst <=2% versus the best of all 27. The old
# notebook catalog had worst-case regret of 104% (RETILE) and 63% (FUSE).
# See notebooks/issue6_walkthrough.ipynb, section 2.
TILE_SCALES = (
    (1.0, 1.0, 1.0),
    (1.0, 1.0, 0.25),
    (0.5, 1.0, 1.0),
    (0.5, 1.0, 0.25),
    (1.0, 0.25, 0.25),
)


@dataclass(frozen=True)
class Action:
    kind: str
    tile: int | None = None


@dataclass
class State:
    schedule: dict   # subgraphs, granularities, tensors_to_retain
    position: int    # index of the group being decided

    @property
    def done(self):
        return self.position >= len(self.schedule["subgraphs"])


# --- integer encoding for RL: 0 = KEEP, 1..T = RETILE, T+1..2T = FUSE -------

def num_actions(num_tiles=len(TILE_SCALES)):
    return 1 + 2 * num_tiles


def encode(action, num_tiles=len(TILE_SCALES)):
    if action.kind == KEEP:
        return 0
    return 1 + action.tile + (num_tiles if action.kind == FUSE else 0)


def decode(index, num_tiles=len(TILE_SCALES)):
    if not 0 <= index < num_actions(num_tiles):
        raise ValueError(f"unknown action index {index}")
    if index == 0:
        return Action(KEEP)
    index -= 1
    return Action(FUSE if index >= num_tiles else RETILE, index % num_tiles)


# --- state ------------------------------------------------------------------

def initial_state(evaluator):
    """Start from the evaluator's valid singleton baseline (one op per group)."""
    schedule = evaluator.baseline()["schedule"]
    schedule.pop("subgraph_latencies", None)
    return State(schedule=schedule, position=0)


def _boundary_outputs(problem, group):
    produced = {t for op in group for t in problem["outputs"][op]}
    consumed = {t for op in group for t in problem["inputs"][op]}
    return produced - consumed, produced & consumed


def tile_for(problem, group, tile_index):
    """Catalog entry -> concrete [w, h, k] that divides the group's output."""
    w_scale, h_scale, k_scale = TILE_SCALES[tile_index]
    native_w, native_h = problem["native_granularity"]
    outputs, _ = _boundary_outputs(problem, group)
    out = next(iter(outputs))
    w = math.gcd(max(1, int(native_w * w_scale)), problem["widths"][out])
    h = math.gcd(max(1, int(native_h * h_scale)), problem["heights"][out])
    depths = [problem["widths"][problem["inputs"][op][0]]
              for op in group if problem["op_types"][op] == "MatMul"]
    k = max(1, int(native_w * k_scale))
    k = math.gcd(k, *depths) if depths else 1
    return [w, h, k]


def _fusable(problem, schedule, i):
    """Cheap structural check that groups i and i+1 can be one subgraph."""
    groups = schedule["subgraphs"]
    if i + 1 >= len(groups):
        return False
    merged = groups[i] + groups[i + 1]
    outputs, internal = _boundary_outputs(problem, merged)
    # One common output shape.
    if len({(problem["widths"][t], problem["heights"][t]) for t in outputs}) != 1:
        return False
    # A tensor consumed inside the group never reaches slow memory, so no
    # later group may need it.
    later = {t for g in groups[i + 2:] for op in g for t in problem["inputs"][op]}
    if internal & later:
        return False
    # A Pointwise op feeding a MatMul inside the group (a "prologue") forces
    # tile w >= K (left input) or h >= K (right input), where K is the
    # MatMul's inner size. Tiles never exceed native, so K > native makes the
    # fusion impossible with any tile.
    producer = {t: op for op in merged for t in problem["outputs"][op]}
    native = problem["native_granularity"][0]
    for op in merged:
        if problem["op_types"][op] != "MatMul":
            continue
        lhs = problem["inputs"][op][0]
        inner = problem["widths"][lhs]
        if inner > native and any(
            t in producer and problem["op_types"][producer[t]] == "Pointwise"
            for t in problem["inputs"][op]
        ):
            return False
    # Connected through shared tensors.
    owners, neighbors = {}, {op: set() for op in merged}
    for op in merged:
        for t in problem["inputs"][op] + problem["outputs"][op]:
            if t in owners and owners[t] != op:
                neighbors[op].add(owners[t])
                neighbors[owners[t]].add(op)
            owners.setdefault(t, op)
    seen, stack = set(), [merged[0]]
    while stack:
        op = stack.pop()
        if op not in seen:
            seen.add(op)
            stack.extend(neighbors[op] - seen)
    return seen == set(merged)


def legal_actions(problem, state, num_tiles=len(TILE_SCALES)):
    """Moves that pass cheap structural checks. Makes no evaluator calls.

    A listed move can still be scored invalid (for example out_of_memory).
    """
    if state.done:
        return []
    actions = [Action(KEEP)] + [Action(RETILE, t) for t in range(num_tiles)]
    if _fusable(problem, state.schedule, state.position):
        actions += [Action(FUSE, t) for t in range(num_tiles)]
    return actions


def apply(problem, state, action):
    """Return the next state. Pure: does not score and does not mutate state."""
    if state.done:
        raise ValueError("state is done")
    schedule, i = deepcopy(state.schedule), state.position
    if action.kind == KEEP:
        return State(schedule, i + 1)
    if action.kind == RETILE:
        schedule["granularities"][i] = tile_for(problem, schedule["subgraphs"][i], action.tile)
        return State(schedule, i + 1)
    if action.kind == FUSE:
        if not _fusable(problem, schedule, i):
            raise ValueError(f"cannot fuse group {i} with the next group")
        merged = schedule["subgraphs"][i] + schedule["subgraphs"][i + 1]
        schedule["subgraphs"][i:i + 2] = [merged]
        schedule["granularities"][i:i + 2] = [tile_for(problem, merged, action.tile)]
        schedule["tensors_to_retain"][i:i + 2] = [[]]
        return State(schedule, i)  # stay on the merged group
    raise ValueError(f"unknown action kind {action.kind!r}")


def check_rules(problem, schedule, baseline):
    """Return the fixed-rule violations of a schedule ([] means it follows them).

    `baseline` is the starting schedule, e.g. initial_state(ev).schedule.
    Makes no evaluator calls; it does not check validity or latency.
    """
    problems = []
    groups = schedule.get("subgraphs", [])
    order = validate(problem)
    if [op for g in groups for op in g] != order:
        problems.append("rule 1: groups must be adjacent runs of the topological order "
                        f"{order}, each op exactly once")
    if any(t is not None for t in schedule.get("traversal_orders", [])):
        problems.append("rule 2: traversal must be raster (omit traversal_orders or use None)")
    if any(r for r in schedule.get("tensors_to_retain", [])):
        problems.append("rule 3: tensors_to_retain must be empty for every group")
    base_tile = {g[0]: t for g, t in zip(baseline["subgraphs"], baseline["granularities"])}
    for i, (g, tile) in enumerate(zip(groups, schedule.get("granularities", []))):
        allowed = [tile_for(problem, g, t) for t in range(len(TILE_SCALES))]
        if len(g) == 1:
            allowed.append(base_tile.get(g[0]))
        if list(tile) not in allowed:
            problems.append(f"rule 4: group {i} tile {tile} is not a catalog or baseline tile")
            break
    return problems
