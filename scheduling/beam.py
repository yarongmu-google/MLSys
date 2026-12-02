"""M5 · Python port of the MLSys 2026 Track A winner's beam search (#24).

Source: Team Vinci (Wenqi Deng), https://github.com/wenqi-deng/mlsys-2026-graph-scheduler
at commit dde1a9f: source/state_search.cpp, candidate_generator.cpp,
retention_policy.cpp, cost_model.cpp and solver.cpp. Apache License 2.0.
Ported to Python and changed for this project as listed under "Changes".

The search, as in their code:
  A state is the set of covered ops, the tensors in slow memory and the tensors
  kept resident in fast memory by the previous subgraph. Each step expands every
  beam state with structural candidates:
    - each ready uncovered op on its own,
    - linear pointwise chains (each next op has one producer and is the only
      consumer of the previous one), up to `max_chain_len` ops,
    - pointwise backward cones of up to `max_candidate_ops` ops, and
    - the same cones with covered producers recomputed, up to
      `max_recompute_depth` levels.
  MatMuls are never fused (their MatMul+pointwise chain is commented out).
  Candidates are sorted larger first, then without recompute, then by tip op,
  and the first `candidate_limit` are evaluated. A candidate must contain every
  uncovered consumer of a tensor the previous subgraph kept resident.
  Tile search: (w, h) halve from min(dim, native) down to 1 and are tried from
  the largest area down; a MatMul takes the largest k that fits. For each tile
  the empty retain set and up to 6 outputs ranked by future reuse are tried. The
  fastest feasible version within the first feasible area wins.
  States with the same (covered, stored, resident) keep the faster one. The beam
  keeps the `beam_width` states with the lowest latency + 0.1 x the base cost of
  the uncovered ops. The search ends at the first step where a beam state covers
  every op with every graph output in slow memory.
  Original settings (solver.cpp): beam 8, 6 ops per cone, chains of 16,
  recompute depth 2, 2 retained outputs, 48 candidates per state; graphs with
  more than 50 ops use beam 4 and 5-op cones; more than 80 ops use beam 5,
  5-op cones, recompute depth 1 and 1 retained output.

Changes for this project:
  1. Scoring. Their C++ scores each tile/retain choice with its own tile
     simulator. Here every choice is scored as a full schedule through the
     shared counter (#15): the state's subgraphs, then the candidate, then a
     fixed completion (each remaining op on its own at its baseline tile; the
     consumer of a retained tensor goes first, at a tile shrunk to fit beside
     it). The candidate's latency is its entry in subgraph_latencies, which does
     not depend on the completion. Infeasible choices count as calls too.
  2. Ephemeral tensors. Their code writes every output that has a consumer
     outside the subgraph to slow memory. Our evaluator, like Example 3 of the
     contest problem, never writes a tensor consumed inside its own subgraph.
     The state follows our evaluator, and a cone that would consume a tensor
     that an uncovered op outside it still needs (and that is not already in
     slow memory) is not a candidate (dropped before the candidate limit, with
     the other legality checks). Every candidate then has exactly one boundary
     output, so a retain set holds at most one tensor.
  3. Traversal. Their MatMul subgraphs use row-snake order. The runner checks
     schedules with a raster-only evaluator, so the default is raster.
     traversal="snake" needs Evaluator(problem, allow_snake=True).
  4. Budget. When the cap runs out the search stops. The result is always the
     best valid full schedule scored so far (at worst the free baseline); the
     beam's own final schedule is reported as `beam_latency`.
  5. Small candidate limits. Their code cuts each state's list to the limit
     and then drops candidates that do not consume the previous step's retained
     tensor; with a small limit that can leave nothing. Here that check comes
     before the limit. And where their code throws when no candidate in any
     state can be placed, this one keeps going down the lists until one can.
     Neither matters at their default limit of 48 on our tuning graphs.

Option (not in their submission): matmul_chains=True turns their commented-out
MatMul + pointwise chain back on (a MatMul extended by linear pointwise ops, up
to `max_chain_len`, generated with the other linear candidates). Its tile search
is the one they use for a single MatMul: (w, h) by area, largest first, the
largest k that fits, and the fastest choice within the first area that fits.
Their evaluator has a separate path for these chains that tries every (w, h)
and k; under the cap that path spends the budget before the search finishes,
so it is not used. Off by default, so `beam` is the faithful port; the runner
registers the option as its own row ("M5 + MatMul chains").
"""
from dataclasses import dataclass
import math
import time

BUDGET_EXHAUSTED = "budget_exhausted"   # the code scheduling.counter returns past the cap
SINGLE, CHAIN, MATMUL_CHAIN, CONE, RECOMPUTE = 0, 1, 2, 3, 4   # their CandidateType values

ORIGINAL = dict(beam_width=8, candidate_limit=48, max_candidate_ops=6, max_chain_len=16,
                max_recompute_depth=2, max_retained_outputs=2, max_search_steps=512)


def original_settings(num_ops):
    """Their SearchConfig defaults with the size adjustments from solver.cpp."""
    settings = dict(ORIGINAL)
    if num_ops > 80:
        settings.update(beam_width=5, max_candidate_ops=5, max_recompute_depth=1, max_retained_outputs=1)
    elif num_ops > 50:
        settings.update(beam_width=4, max_candidate_ops=5)
    return settings


def _halvings(start):
    values, x = [], start
    while x >= 1:
        values.append(x)
        if x == 1:
            break
        x = max(1, x // 2)
    return sorted(set(values), reverse=True)


class _Exhausted(Exception):
    pass


@dataclass(frozen=True)
class _Candidate:
    kind: int
    tip: int
    ops: tuple        # topologically sorted
    recompute: bool


@dataclass(frozen=True)
class _State:
    steps: tuple      # (ops, tile, retain, traversal) per subgraph
    covered: frozenset
    stored: frozenset
    resident: frozenset
    latency: float


class _Graph:
    """Read-only indexes, built as in their graph_utils.cpp."""

    def __init__(self, problem):
        p = self.problem = problem
        tensors, ops = len(p["widths"]), len(p["op_types"])
        self.producer = [-1] * tensors
        self.consumers = [[] for _ in range(tensors)]      # one entry per use
        for op in range(ops):
            for t in p["outputs"][op]:
                self.producer[t] = op
            for t in p["inputs"][op]:
                self.consumers[t].append(op)
        self.is_input = [self.producer[t] == -1 for t in range(tensors)]
        self.is_output = [not self.consumers[t] for t in range(tensors)]
        self.pred = [sorted({self.producer[t] for t in p["inputs"][op] if self.producer[t] != -1})
                     for op in range(ops)]
        succ = [set() for _ in range(ops)]
        for op in range(ops):
            for q in self.pred[op]:
                succ[q].add(op)
        self.succ = [sorted(s) for s in succ]
        self.matmul = [kind == "MatMul" for kind in p["op_types"]]
        self.out = [p["outputs"][op][0] for op in range(ops)]
        self.elements = [w * h for w, h in zip(p["widths"], p["heights"])]
        self.topo = self.topo_sort_subset(range(ops))
        if len(self.topo) != ops:
            raise ValueError("graph is not a DAG")

    def inner_dim(self, op):
        p = self.problem
        lhs, rhs = p["inputs"][op]
        if p["widths"][lhs] == p["heights"][rhs]:
            return p["widths"][lhs]
        if p["heights"][lhs] == p["widths"][rhs]:
            return p["heights"][lhs]
        raise ValueError(f"MatMul {op}: dimension mismatch")

    def topo_sort_subset(self, ops):
        """Kahn's algorithm with a FIFO queue, seeded in the given order."""
        keep = set(ops)
        indegree = {op: sum(q in keep for q in self.pred[op]) for op in ops}
        queue = [op for op in ops if indegree[op] == 0]
        order = []
        for op in queue:                     # the list grows while we walk it
            order.append(op)
            for s in self.succ[op]:
                if s in keep:
                    indegree[s] -= 1
                    if indegree[s] == 0:
                        queue.append(s)
        return order

    def boundary_outputs(self, ops):
        """Our evaluator's rule: outputs not consumed inside the subgraph."""
        consumed = {t for op in ops for t in self.problem["inputs"][op]}
        return sorted({self.out[op] for op in ops} - consumed)

    def external_inputs(self, ops):
        inside = set(ops)
        return sorted({t for op in ops for t in self.problem["inputs"][op]
                       if self.producer[t] == -1 or self.producer[t] not in inside})


class BeamSearch:
    filter_before_limit = True   # change 5; their code applies the resident check after the limit
    rescue = True                # change 5; their code throws when no candidate can be placed

    def __init__(self, problem, counter, settings, traversal="raster", matmul_chains=False):
        self.matmul_chains = matmul_chains
        self.g = _Graph(problem)
        self.p, self.counter, self.cfg, self.traversal = problem, counter, settings, traversal
        baseline = counter.evaluator.baseline()["schedule"]
        self.baseline_tile = {group[0]: tile for group, tile in zip(baseline["subgraphs"], baseline["granularities"])}
        self.best_latency = counter.baseline_latency
        self.best_schedule = dict(subgraphs=baseline["subgraphs"], granularities=baseline["granularities"],
                                  tensors_to_retain=baseline["tensors_to_retain"])
        self.invalid_codes, self.completion_failures, self.stranding_cones = {}, 0, 0

    # --- state helpers ------------------------------------------------------

    def available(self, st, t):
        return t in st.stored or t in st.resident

    def complete(self, st):
        return (len(st.covered) == len(self.g.topo)
                and all(t in st.stored for t, out in enumerate(self.g.is_output) if out))

    def estimate(self, st):
        base = self.p["base_costs"]
        return st.latency + sum(0.10 * base[op] for op in range(len(base)) if op not in st.covered)

    def rank(self, states):
        """Beam order: estimate, then more covered ops. Exact ties keep the order
        the states were first reached (their C++ leaves ties to hash-map order)."""
        return sorted(states, key=lambda s: (self.estimate(s), -len(s.covered)))

    # --- candidate generation (candidate_generator.cpp) ----------------------

    def generate(self, st):
        candidates, seen = [], set()
        for c in self._linear(st) + self._cones(st, False) + self._cones(st, True):
            key = (c.kind, c.ops, c.recompute)
            if key in seen:
                continue
            seen.add(key)
            if self.strands_tensor(st, c):        # change 2: not a legal subgraph for us
                self.stranding_cones += 1
                continue
            candidates.append(c)
        return candidates

    def _linear(self, st):
        g, out = self.g, []
        for op in g.topo:
            if op in st.covered:
                continue
            if any(not g.is_input[t] and not self.available(st, t) for t in self.p["inputs"][op]):
                continue
            ops = [op]
            out.append(_Candidate(SINGLE, op, (op,), False))
            if g.matmul[op] and not self.matmul_chains:
                continue
            kind = MATMUL_CHAIN if g.matmul[op] else CHAIN
            while len(ops) < self.cfg["max_chain_len"]:
                tail = ops[-1]
                if len(g.succ[tail]) != 1:
                    break
                nxt = g.succ[tail][0]
                if not self._extendable(st, ops, nxt):
                    break
                ops.append(nxt)
                out.append(_Candidate(kind, nxt, tuple(ops), False))
        return out

    def _extendable(self, st, ops, nxt):
        g = self.g
        if nxt in st.covered or g.matmul[nxt] or len(g.pred[nxt]) != 1:
            return False
        for t in self.p["inputs"][nxt]:
            if g.producer[t] != -1 and g.producer[t] in ops:
                continue
            if not g.is_input[t] and not self.available(st, t):
                return False
        return True

    def _expand(self, st, op, budget, depth, allow, inside, used):
        g = self.g
        if op in inside:
            return True
        if g.matmul[op] or budget[0] <= 0:
            return False
        inside.add(op)
        budget[0] -= 1
        for t in self.p["inputs"][op]:
            q = g.producer[t]
            if q == -1:
                continue
            if q not in st.covered:
                if not self._expand(st, q, budget, depth + 1, allow, inside, used):
                    return False
                continue
            if allow and depth < self.cfg["max_recompute_depth"]:
                used[0] = True
                if not self._expand(st, q, budget, depth + 1, False, inside, used):
                    return False
                continue
            if not self.available(st, t) and not g.is_input[t]:
                return False
        return True

    def _cones(self, st, allow_recompute):
        g, out = self.g, []
        for tip in g.topo:
            if tip in st.covered or g.matmul[tip]:
                continue
            inside, used = set(), [False]
            if not self._expand(st, tip, [self.cfg["max_candidate_ops"]], 0, allow_recompute, inside, used):
                continue
            ops = g.topo_sort_subset(sorted(inside))
            if len(ops) <= 1:
                continue
            if not all(self.available(st, t) for t in g.external_inputs(ops)):
                continue
            out.append(_Candidate(RECOMPUTE if used[0] else CONE, tip, tuple(ops), used[0]))
        return out

    # --- checks before scoring (state_search.cpp, plus change 2) ------------

    def boundary(self, ops):
        """Outputs written to slow memory or retained. Change 2: our evaluator's rule."""
        return self.g.boundary_outputs(ops)

    def consumes_residents(self, st, cand):
        for t in st.resident:
            if t in st.stored:
                continue
            if any(c not in st.covered and c not in cand.ops for c in self.g.consumers[t]):
                return False
        return True

    def strands_tensor(self, st, cand):
        """Change 2: the cone would consume a tensor an uncovered op outside still needs."""
        g, inside = self.g, set(cand.ops)
        consumed = {t for op in cand.ops for t in self.p["inputs"][op]}
        for op in cand.ops:
            t = g.out[op]
            if t in consumed and t not in st.stored and any(
                    c not in st.covered and c not in inside for c in g.consumers[t]):
                return True
        return False

    # --- retention (retention_policy.cpp) -----------------------------------

    def _ready_with(self, st, fresh, consumer):
        g = self.g
        return all(t == fresh or g.is_input[t] or self.available(st, t) for t in self.p["inputs"][consumer])

    def _retention_score(self, st, t):
        g = self.g
        if g.is_output[t]:
            return -1.0
        remaining = ready = 0
        nearest = 1 << 20
        for c in g.consumers[t]:
            if c in st.covered:
                continue
            remaining += 1
            if not self._ready_with(st, t, c):
                continue
            ready += 1
            if g.producer[t] != -1:
                nearest = min(nearest, max(1, c - g.producer[t]))
        if remaining != 1 or ready != 1:
            return -1.0
        transfer = g.elements[t] / self.p["slow_memory_bandwidth"]
        return transfer * 2.0 / max(1, nearest)

    def retention_choices(self, st, boundary):
        choices = [()]
        limit = self.cfg["max_retained_outputs"]
        if limit <= 0:
            return choices
        capacity = self.p["fast_memory_capacity"]
        ranked = sorted(((score, t) for t in boundary if self.g.elements[t] <= capacity
                         for score in [self._retention_score(st, t)] if score > 0),
                        key=lambda pair: (-pair[0], pair[1]))
        picks = [t for _, t in ranked[:6]]
        choices += [(t,) for t in picks]
        if limit >= 2:
            choices += [(a, b) for i, a in enumerate(picks) for b in picks[i + 1:]
                        if self.g.elements[a] + self.g.elements[b] <= capacity]
        return choices

    # --- scoring through the counter (change 1) ------------------------------

    def _shrunk_tile(self, op, reserved):
        """The evaluator's baseline tile rule with `reserved` elements already in use."""
        p, native = self.p, self.p["native_granularity"][0]
        out = self.g.out[op]
        w, h = math.gcd(native, p["widths"][out]), math.gcd(native, p["heights"][out])
        mm = self.g.matmul[op]
        k = math.gcd(native, p["widths"][p["inputs"][op][0]]) if mm else 1
        while True:
            ws = w * k + h * k + w * h if mm else (len(set(p["inputs"][op])) + 1) * w * h
            if ws + reserved <= p["fast_memory_capacity"]:
                return [w, h, k]
            if w >= h and w > 1:
                w = math.gcd(w, w // 2)
            elif h > 1:
                h = math.gcd(h, h // 2)
            elif k > 1:
                k = math.gcd(k, k // 2)
            else:
                return None

    def completion(self, covered, resident):
        """Each remaining op alone at its baseline tile; a retained tensor's consumer first."""
        g, steps = self.g, []
        remaining = [op for op in g.topo if op not in covered]
        if resident:
            consumers = {c for t in resident for c in g.consumers[t] if c not in covered}
            if len(consumers) != 1:
                return None
            first = consumers.pop()
            tile = self._shrunk_tile(first, sum(g.elements[t] for t in resident))
            if tile is None:
                return None
            steps.append(((first,), tile, (), None))
            remaining.remove(first)
        steps += [((op,), self.baseline_tile[op], (), None) for op in remaining]
        return steps

    def schedule(self, steps):
        schedule = dict(subgraphs=[list(s[0]) for s in steps], granularities=[list(s[1]) for s in steps],
                        tensors_to_retain=[list(s[2]) for s in steps])
        if any(s[3] is not None for s in steps):
            schedule["traversal_orders"] = [None if s[3] is None else list(s[3]) for s in steps]
        return schedule

    def score(self, st, cand, step):
        """Latency of `step` after `st`, or None if infeasible. One counted call."""
        ops, _, retain, _ = step
        tail = self.completion(st.covered | set(ops), frozenset(retain))
        if tail is None:
            return None
        schedule = self.schedule(st.steps + (step,) + tuple(tail))
        result = self.counter.score(schedule)
        if result.get("code") == BUDGET_EXHAUSTED:
            raise _Exhausted
        if not result["valid"]:
            code = result.get("code")
            self.invalid_codes[code] = self.invalid_codes.get(code, 0) + 1
            if result.get("step") is not None and result["step"] > len(st.steps):
                self.completion_failures += 1
            return None
        if result["total_latency"] < self.best_latency:
            self.best_latency, self.best_schedule = result["total_latency"], schedule
        return result["subgraph_latencies"][len(st.steps)]

    # --- tile search (cost_model.cpp) ---------------------------------------

    def _snake(self, rows, cols):
        return tuple(r * cols + (c if r % 2 == 0 else cols - 1 - c) for r in range(rows) for c in range(cols))

    def at_granularity(self, st, cand, tile, boundary, has_matmul):
        traversal = None
        if self.traversal == "snake" and has_matmul:
            out = self.g.out[cand.tip]
            traversal = self._snake(-(-self.p["heights"][out] // tile[1]), -(-self.p["widths"][out] // tile[0]))
        best = None
        for retain in self.retention_choices(st, boundary):
            step = (cand.ops, tuple(tile), retain, traversal)
            latency = self.score(st, cand, step)
            if latency is not None and (best is None or latency < best[0]):
                best = (latency, step)
        return best

    def evaluate(self, st, cand):
        g, p = self.g, self.p
        out = g.out[cand.tip]
        native_w, native_h = p["native_granularity"]
        widths, heights = _halvings(min(p["widths"][out], native_w)), _halvings(min(p["heights"][out], native_h))
        spatial = sorted(((w, h) for w in widths for h in heights), key=lambda wh: (-wh[0] * wh[1], -wh[0], -wh[1]))
        has_matmul = any(g.matmul[op] for op in cand.ops)
        boundary = self.boundary(cand.ops)
        k_choices = [1]
        if has_matmul:
            k_choices = _halvings(min([max(1, native_w)] + [g.inner_dim(op) for op in cand.ops if g.matmul[op]]))
        single_matmul = len(cand.ops) == 1 and has_matmul
        best, area = None, None
        if single_matmul or not has_matmul or cand.kind == MATMUL_CHAIN:
            for w, h in spatial:
                if area is not None and w * h != area and best is not None:
                    return best
                area = w * h
                for k in k_choices:
                    found = self.at_granularity(st, cand, (w, h, k), boundary, has_matmul)
                    if found is None:
                        continue
                    if best is None or found[0] < best[0]:
                        best = found
                    break                      # the first feasible k is the largest
            return best
        for w, h in spatial:                   # other mixed candidates: never generated
            for k in k_choices:
                found = self.at_granularity(st, cand, (w, h, k), boundary, has_matmul)
                if found is not None and (best is None or found[0] < best[0]):
                    best = found
        return best

    # --- beam search (state_search.cpp) --------------------------------------

    def expand(self, st, cand, expanded):
        """Evaluate one candidate; append the next state if it fits. Returns whether it did."""
        if not self.filter_before_limit and not self.consumes_residents(st, cand):
            return False
        found = self.evaluate(st, cand)
        if found is None:
            return False
        latency, step = found
        boundary = self.boundary(cand.ops)
        expanded.append(_State(st.steps + (step,), st.covered | set(cand.ops),
                               st.stored | (set(boundary) - set(step[2])), frozenset(step[2]),
                               st.latency + latency))
        return True

    def run(self):
        g = self.g
        stored = frozenset(t for t, is_input in enumerate(g.is_input) if is_input)
        beam = [_State((), frozenset(), stored, frozenset(), 0.0)]
        complete, stuck, steps = None, False, 0
        for steps in range(1, self.cfg["max_search_steps"] + 1):
            for st in beam:
                if self.complete(st) and (complete is None or st.latency < complete.latency):
                    complete = st
            if complete is not None:
                break
            expanded, rest = [], []
            for st in beam:
                candidates = sorted(self.generate(st), key=lambda c: (-len(c.ops), c.recompute, c.tip))
                if self.filter_before_limit:
                    candidates = [c for c in candidates if self.consumes_residents(st, c)]
                limit = self.cfg["candidate_limit"]
                for cand in candidates[:limit]:
                    self.expand(st, cand, expanded)
                rest.append((st, candidates[limit:]))
            if not expanded and self.rescue:    # change 5: go past the limit, never stop stuck
                for st, more in rest:
                    for cand in more:
                        if self.expand(st, cand, expanded):
                            break
                    if expanded:
                        break
            if not expanded:
                stuck = True
                break
            merged = {}
            for st in expanded:
                key = (st.covered, st.stored, st.resident)
                if key not in merged or st.latency < merged[key].latency:
                    merged[key] = st
            beam = self.rank(merged.values())[:self.cfg["beam_width"]]
        return complete, stuck, steps


def beam_search(problem, counter, *, beam_width=None, candidate_limit=None, traversal="raster",
                matmul_chains=False, **overrides):
    """Run M5 through `counter` (a CountedEvaluator). Returns a result dict.

    beam_width, candidate_limit: the two knobs tuned under the cap (None keeps the
    original size-dependent value). Other original settings can be overridden by
    name (max_candidate_ops, max_chain_len, max_recompute_depth,
    max_retained_outputs, max_search_steps). matmul_chains: see the module
    docstring (off = their submission).
    """
    settings = original_settings(len(problem["op_types"]))
    for name, value in dict(overrides, beam_width=beam_width, candidate_limit=candidate_limit).items():
        if name not in settings:
            raise ValueError(f"unknown setting {name!r}")
        if value is None:
            continue
        if type(value) is not int or value < (0 if name in ("max_recompute_depth", "max_retained_outputs") else 1):
            raise ValueError(f"{name} must be a positive integer")
        settings[name] = value
    if traversal not in ("raster", "snake"):
        raise ValueError('traversal must be "raster" or "snake"')
    started = time.perf_counter()
    if type(matmul_chains) is not bool:
        raise ValueError("matmul_chains must be True or False")
    search = BeamSearch(problem, counter, settings, traversal, matmul_chains)
    complete, stuck, exhausted = None, False, False
    try:
        complete, stuck, steps = search.run()
    except _Exhausted:
        exhausted, steps = True, None
    schedule, latency = search.best_schedule, search.best_latency
    return dict(schedule=schedule, latency=latency, baseline_latency=counter.baseline_latency,
                ratio=latency / counter.baseline_latency,
                finished=complete is not None, stuck=stuck, stopped_by_cap=exhausted, search_steps=steps,
                beam_latency=None if complete is None else complete.latency,
                subgraphs=len(schedule["subgraphs"]),
                recomputed_ops=sum(len(g) for g in schedule["subgraphs"]) - len(problem["op_types"]),
                retained=sum(len(r) for r in schedule["tensors_to_retain"]),
                invalid_codes=search.invalid_codes, completion_failures=search.completion_failures,
                stranding_cones=search.stranding_cones,
                matmul_groups=sum(len(g) > 1 and any(search.g.matmul[op] for op in g) for g in schedule["subgraphs"]),
                settings=dict(settings, traversal=traversal, matmul_chains=matmul_chains),
                seconds=time.perf_counter() - started, **counter.summary())
