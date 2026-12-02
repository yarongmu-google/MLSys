"""M5 sanity check and budget tuning (#24). Tuning graphs only.

    python3 scripts/setup_vinci.py                    # once: their binary + simulator bridge
    python3 scripts/run_beam.py sanity                # uncapped, released benchmarks
    python3 scripts/run_beam.py tune --jobs 8         # capped grid, validation + released
    python3 scripts/run_beam.py tune --jobs 8 --matmul-chains   # the same grid for M5 + MatMul chains

sanity: on the 5 released benchmarks (1, 5, 9, 13, 17), without a cap:
  binary       their own solver: its latency under their simulator and under ours
  port+theirs  scheduling/beam.py driven by their simulator and their output rule
               (a tensor with an outside consumer is written). This checks the
               search logic: it should rebuild the binary's schedule exactly.
  M5 snake     the real port (our evaluator, counted), with their snake order
  M5 raster    the real port as the runner uses it (raster only)
tune: beam_width x candidate_limit at the shared cap (8 x ops) on the validation
split and the released benchmarks; records every setting tried and its calls.

Writes docs/results/m5/sanity.json and docs/results/m5/tuning.json
(tuning-matmul-chains.json with --matmul-chains).
"""
import argparse
import ctypes
from collections import defaultdict
import json
import math
from multiprocessing import Pool
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluator import Evaluator  # noqa: E402
from experiments.run import SIZE_BUCKETS  # noqa: E402
from experiments.splits import RELEASED, RELEASED_BENCHMARKS, problems  # noqa: E402
from scheduling import CountedEvaluator, default_cap, greedy  # noqa: E402
from scheduling.beam import BeamSearch, beam_search, original_settings  # noqa: E402

OUT = ROOT / "docs/results/m5"
VINCI = ROOT / "external/vinci/build"
UNCAPPED = 10**12
BEAMS, LIMITS = (1, 2, 3, 4), (1, 2, 3, 4, 6, 8)


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


# --- sanity ------------------------------------------------------------------

class TheirSimulator:
    """Their TileSimulator through scripts/vinci_sim.cpp (sanity check only)."""

    def __init__(self, problem):
        name = "libvinci_sim.dylib" if sys.platform == "darwin" else "libvinci_sim.so"
        self.lib = ctypes.CDLL(str(VINCI / name))
        self.lib.vinci_create.restype = ctypes.c_void_p
        self.lib.vinci_create.argtypes = [ctypes.c_char_p]
        self.lib.vinci_simulate.restype = ctypes.c_double
        self.lib.vinci_simulate.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.vinci_destroy.argtypes = [ctypes.c_void_p]
        self.handle = self.lib.vinci_create(json.dumps(problem).encode())
        if not self.handle:
            raise RuntimeError("their simulator rejected the problem")

    def __call__(self, request):
        latency = self.lib.vinci_simulate(self.handle, json.dumps(request).encode())
        if latency == -2.0:
            raise RuntimeError(f"bad simulator request: {request}")
        return None if latency < 0 else latency

    def close(self):
        self.lib.vinci_destroy(self.handle)


class TheirRules(BeamSearch):
    """The port's search driven by their simulator and their output rule, with
    their snake order, their candidate-limit order and no rescue (scheduling/beam.py
    changes 1, 2, 3 and 5 undone; change 4 does not apply without a cap).

    With `seed`, exact ties in the beam order are broken in a random order, as a
    stand-in for their C++, which leaves them to hash-map iteration order.
    """
    filter_before_limit = False
    rescue = False

    def __init__(self, problem, counter, simulator, seed=None):
        super().__init__(problem, counter, original_settings(len(problem["op_types"])), traversal="snake")
        self.simulator = simulator
        self.rng = None if seed is None else random.Random(seed)

    def rank(self, states):
        states = list(states)
        if self.rng is not None:
            self.rng.shuffle(states)
        return super().rank(states)

    def boundary(self, ops):
        g, inside = self.g, set(ops)
        return sorted({g.out[op] for op in ops
                       if g.is_output[g.out[op]] or any(c not in inside for c in g.consumers[g.out[op]])})

    def strands_tensor(self, st, cand):
        return False

    def score(self, st, cand, step):
        ops, tile, retain, traversal = step
        out = self.g.out[cand.tip]
        rows, cols = -(-self.p["heights"][out] // tile[1]), -(-self.p["widths"][out] // tile[0])
        return self.simulator(dict(covered=sorted(st.covered), stored=sorted(st.stored), resident=sorted(st.resident),
                                   kind=cand.kind, tip=cand.tip, ops=list(ops), tile=list(tile), retain=list(retain),
                                   order=list(traversal) if traversal is not None else list(range(rows * cols))))


def steps_of(schedule):
    traversal = schedule.get("traversal_orders") or [None] * len(schedule["subgraphs"])
    return [(list(g), list(t), sorted(r), o) for g, t, r, o in
            zip(schedule["subgraphs"], schedule["granularities"], schedule["tensors_to_retain"], traversal)]


def raster(schedule):
    schedule = {k: v for k, v in schedule.items() if k not in ("traversal_orders", "subgraph_latencies")}
    return schedule


def their_rules_runs(problem, ev, simulator, tie_orders):
    """The default tie order, then `tie_orders` random ones: (steps, latency) each."""
    runs = []
    for seed in (None, *range(tie_orders)):
        search = TheirRules(problem, CountedEvaluator(ev, UNCAPPED), simulator, seed=seed)
        complete, _, _ = search.run()
        runs.append((steps_of(search.schedule(complete.steps)), complete.latency))
    return runs


def sanity(tie_orders):
    rows = []
    for number in RELEASED_BENCHMARKS:
        path = ROOT / f"benchmarks/mlsys-2026-{number}.json"
        problem = json.loads(path.read_text())
        ops = len(problem["op_types"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            subprocess.run([str(VINCI / "mlsys"), str(path), str(out)], check=True, capture_output=True)
            binary = json.loads(out.read_text())
        binary_own = sum(binary["subgraph_latencies"])
        with Evaluator(problem, allow_snake=True) as ev, Evaluator(problem) as raster_ev:
            base = ev.baseline()["evaluation"]["total_latency"]
            binary_ours = ev.evaluate(raster(binary) | {"traversal_orders": binary["traversal_orders"]})
            binary_raster = raster_ev.evaluate(raster(binary))
            simulator = TheirSimulator(problem)
            try:
                runs = their_rules_runs(problem, ev, simulator, tie_orders)
            finally:
                simulator.close()
            snake = beam_search(problem, CountedEvaluator(ev, UNCAPPED), traversal="snake")
            plain = beam_search(problem, CountedEvaluator(raster_ev, UNCAPPED))
            m2 = greedy(problem, CountedEvaluator(raster_ev, default_cap(problem)), shortlist=3)
        expected = steps_of(binary)
        as_set = lambda steps: sorted(json.dumps(s) for s in steps)
        (port_theirs, port_latency), gaps = runs[0], [latency / binary_own - 1 for _, latency in runs[1:]]
        ratio = lambda r: r["total_latency"] / base if r["valid"] else None
        rows.append(dict(
            benchmark=number, ops=ops, baseline_latency=base,
            binary=dict(own_latency=binary_own, ours_snake=ratio(binary_ours), ours_raster=ratio(binary_raster),
                        subgraphs=len(binary["subgraphs"]), retained=sum(map(len, binary["tensors_to_retain"])),
                        recomputed=sum(map(len, binary["subgraphs"])) - ops),
            port_their_rules=dict(identical=port_theirs == expected,
                                  matching_subgraphs=sum(a == b for a, b in zip(port_theirs, expected)),
                                  subgraphs=len(port_theirs), own_latency=port_latency,
                                  own_latency_gap=port_latency / binary_own - 1,
                                  tie_orders=tie_orders, gap_min=min(gaps, default=None), gap_max=max(gaps, default=None),
                                  orders_matching_latency=sum(abs(g) < 1e-9 for g in gaps),
                                  orders_identical=sum(steps == expected for steps, _ in runs[1:]),
                                  orders_same_subgraphs=sum(as_set(steps) == as_set(expected) for steps, _ in runs[1:])),
            m5_snake={k: snake[k] for k in ("ratio", "calls", "invalid", "subgraphs", "retained", "recomputed_ops",
                                            "seconds", "stranding_cones")},
            m5_raster={k: plain[k] for k in ("ratio", "calls", "invalid", "subgraphs", "retained", "recomputed_ops",
                                             "seconds", "stranding_cones")},
            m2_k3_cap8=dict(ratio=m2["ratio"], calls=m2["calls"])))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sanity.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("binary and M5/M2 columns: latency / our baseline (lower is better); own = their simulator's total")
    print(f"port+theirs: default tie order, then {tie_orders} random tie orders (gap = latency / binary's - 1)\n")
    print(f"{'bench':>5} {'ops':>4} | {'binary own':>12} {'ours snake':>10} {'raster':>7} | {'port+theirs':>11} "
          f"{'gap':>8} {'tie-order gaps':>19} {'= latency':>9} {'= groups':>8} | {'M5 snake':>8} {'M5 raster':>9} "
          f"{'calls/op':>8} | {'M2 k3':>6}")
    for r in rows:
        b, t = r["binary"], r["port_their_rules"]
        fmt = lambda x: f"{x:.4f}" if x is not None else "invalid"
        spread = f"{t['gap_min']:+.4%} .. {t['gap_max']:+.4%}" if tie_orders else "-"
        print(f"{r['benchmark']:>5} {r['ops']:>4} | {b['own_latency']:>12.0f} {fmt(b['ours_snake']):>10} {fmt(b['ours_raster']):>7} | "
              f"{'identical' if t['identical'] else 'differs':>11} {t['own_latency_gap']:>+8.4%} {spread:>19} "
              f"{t['orders_matching_latency']:>9} {t['orders_same_subgraphs']:>8} | "
              f"{r['m5_snake']['ratio']:>8.4f} {r['m5_raster']['ratio']:>9.4f} {r['m5_raster']['calls'] / r['ops']:>8.1f} | {r['m2_k3_cap8']['ratio']:>6.4f}")
    print(f"\nwrote {(OUT / 'sanity.json').relative_to(ROOT)}")


# --- tune --------------------------------------------------------------------

def tune_graph(job):
    (path, family, problem), calls_per_op, matmul_chains = job
    ops = len(problem["op_types"])
    rows = []
    with Evaluator(problem) as ev:
        for beam in (None, *BEAMS):
            for limit in ((None,) if beam is None else LIMITS):
                r = beam_search(problem, CountedEvaluator(ev, calls_per_op * ops), beam_width=beam, candidate_limit=limit,
                                matmul_chains=matmul_chains)
                assert ev.evaluate(r["schedule"])["valid"], (path, beam, limit)
                rows.append(dict(setting="original" if beam is None else f"beam {beam} x {limit}", beam_width=beam,
                                 candidate_limit=limit, path=path, ops=ops,
                                 split=RELEASED if family == RELEASED else "validation",
                                 size=next(name for top, name in SIZE_BUCKETS if ops <= top),
                                 **{k: r[k] for k in ("ratio", "calls", "invalid", "finished", "stopped_by_cap",
                                                      "stuck", "seconds")}))
    return rows


def tune(jobs, calls_per_op, limit, matmul_chains=False):
    graphs = list(problems(ROOT / "build/synthetic", "validation"))[:limit] + list(problems(ROOT, RELEASED))
    work = [(graph, calls_per_op, matmul_chains) for graph in graphs]
    if jobs > 1:
        with Pool(jobs) as pool:
            rows = [row for graph_rows in pool.imap(tune_graph, work) for row in graph_rows]
    else:
        rows = [row for item in work for row in tune_graph(item)]
    by = defaultdict(list)
    for row in rows:
        by[row["setting"]].append(row)
    summary = []
    for setting, group in by.items():
        ops = sum(r["ops"] for r in group)
        summary.append(dict(setting=setting, beam_width=group[0]["beam_width"],
                            candidate_limit=group[0]["candidate_limit"], graphs=len(group),
                            ratio=geomean([r["ratio"] for r in group]),
                            validation=geomean([r["ratio"] for r in group if r["split"] == "validation"]),
                            released=geomean([r["ratio"] for r in group if r["split"] == RELEASED]),
                            worst=max(r["ratio"] for r in group), calls_per_op=sum(r["calls"] for r in group) / ops,
                            invalid_per_op=sum(r["invalid"] for r in group) / ops,
                            finished=sum(r["finished"] for r in group) / len(group),
                            stopped_by_cap=sum(r["stopped_by_cap"] for r in group) / len(group),
                            stuck=sum(r["stuck"] for r in group) / len(group),
                            ms_per_graph=1000 * sum(r["seconds"] for r in group) / len(group),
                            calls_spent=sum(r["calls"] for r in group)))
    chosen = min((s for s in summary if s["beam_width"] is not None), key=lambda s: (s["ratio"], s["calls_per_op"]))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("tuning-matmul-chains.json" if matmul_chains else "tuning.json")
    out.write_text(json.dumps(dict(
        calls_per_op=calls_per_op, matmul_chains=matmul_chains, graphs=len(graphs), chosen=chosen["setting"],
        total_calls_spent=sum(r["calls"] for r in rows), summary=summary, rows=rows), indent=1) + "\n")
    print(f"cap = {calls_per_op} x ops, {len(graphs)} graphs (validation + released); ratio = geomean latency / baseline\n")
    print(f"{'setting':<14} {'ratio':>7} {'valid.':>7} {'released':>8} {'worst':>6} {'calls/op':>8} "
          f"{'invalid/op':>10} {'finished':>8} {'cut by cap':>10} {'stuck':>6} {'ms/graph':>8}")
    for s in sorted(summary, key=lambda s: s["ratio"]):
        print(f"{s['setting']:<14} {s['ratio']:>7.4f} {s['validation']:>7.4f} {s['released']:>8.4f} {s['worst']:>6.3f} "
              f"{s['calls_per_op']:>8.2f} {s['invalid_per_op']:>10.2f} {s['finished']:>8.0%} {s['stopped_by_cap']:>10.0%} "
              f"{s['stuck']:>6.0%} {s['ms_per_graph']:>8.0f}")
    print(f"\nchosen: {chosen['setting']} (lowest geomean ratio, then fewest calls); "
          f"tuning spent {sum(r['calls'] for r in rows):,} evaluator calls")
    print(f"wrote {out.relative_to(ROOT)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sanity")
    s.add_argument("--tie-orders", type=int, default=20, help="random tie orders for the port+theirs check")
    t = sub.add_parser("tune")
    t.add_argument("--jobs", type=int, default=1)
    t.add_argument("--calls-per-op", type=int, default=8)
    t.add_argument("--limit", type=int, default=None, help="only the first N validation graphs")
    t.add_argument("--matmul-chains", action="store_true", help="tune M5 + MatMul chains instead")
    args = parser.parse_args(argv)
    if args.command == "sanity":
        sanity(args.tie_orders)
    else:
        tune(args.jobs, args.calls_per_op, args.limit, args.matmul_chains)


if __name__ == "__main__":
    main()
