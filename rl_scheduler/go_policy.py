"""M4-GO: the M4 policy with a GO-style graph encoder.

Adapted from "Transferable Graph Optimizers for ML Compilers" (Zhou et al.,
NeurIPS 2020): every op gets an embedding from a GraphSAGE encoder (own
features + predecessors + successors) followed by a Transformer layer over all
ops in topological order, so each decision can see the whole graph. Unlike GO,
we keep our sequential shared moves (KEEP / RETILE / FUSE at a cursor), the
shared counter and the same trainer, so the only change versus M4 is graph
context.

The encoder runs once per episode. Each decision reads the mean embedding of
the current group, of the next group, of the whole graph, plus M4's 21 local
features, and outputs the same 11 move scores.
"""
import math

import torch
from torch import nn

from evaluator.problem import validate
from rl_scheduler.policy import NUM_FEATURES, features
from scheduling import num_actions

NODE_FEATURES = 11


def node_features(problem):
    """Static per-op features (op index order) and directed neighbour lists."""
    native = problem["native_granularity"][0]
    capacity = problem["fast_memory_capacity"]
    order = validate(problem)
    rank = {op: i for i, op in enumerate(order)}
    producer = {t: op for op, outs in enumerate(problem["outputs"]) for t in outs}
    preds = [sorted({producer[t] for t in ins if t in producer}) for ins in problem["inputs"]]
    succs = [[] for _ in preds]
    for op, ps in enumerate(preds):
        for p in ps:
            succs[p].append(op)
    lg = lambda x: math.log2(max(x, 1e-12))  # noqa: E731
    rows = []
    n = len(order)
    for op, kind in enumerate(problem["op_types"]):
        out = problem["outputs"][op][0]
        w, h = problem["widths"][out], problem["heights"][out]
        inner = problem["widths"][problem["inputs"][op][0]] if kind == "MatMul" else native
        rows.append([
            float(kind == "MatMul"),
            lg(w / native) / 4, lg(h / native) / 4, lg(inner / native) / 4,
            lg(w * h / capacity) / 4,
            math.log10(problem["base_costs"][op]) / 4,
            len(preds[op]) / 4, len(succs[op]) / 4,
            rank[op] / max(1, n - 1),
            lg(capacity / native ** 2) / 4,
            math.log10(problem["slow_memory_bandwidth"]) / 4,
        ])
    return torch.tensor(rows, dtype=torch.float32), preds, succs, order


class SageLayer(nn.Module):
    """GraphSAGE-style layer: own state + mean of predecessors + mean of successors."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(3 * d_in, d_out)

    def forward(self, h, pred_mean, succ_mean):
        return torch.relu(self.lin(torch.cat([h, pred_mean @ h, succ_mean @ h], dim=-1)))


def _mean_matrix(neighbours, n):
    m = torch.zeros(n, n)
    for i, ns in enumerate(neighbours):
        if ns:
            m[i, ns] = 1.0 / len(ns)
    return m


class GOPolicy(nn.Module):
    def __init__(self, hidden=64, heads=4):
        super().__init__()
        self.embed = nn.Linear(NODE_FEATURES, hidden)
        self.sage = nn.ModuleList([SageLayer(hidden, hidden), SageLayer(hidden, hidden)])
        self.attention = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=2 * hidden,
                                                    dropout=0.0, batch_first=True)
        head_in = 3 * hidden + NUM_FEATURES
        self.norm = nn.LayerNorm(3 * hidden)   # keeps graph context on the same scale as local features
        self.net = nn.Sequential(nn.Linear(head_in, 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh(),
                                 nn.Linear(64, num_actions()))
        self.critic = nn.Sequential(nn.Linear(head_in, 64), nn.Tanh(), nn.Linear(64, 1))
        self.hidden = hidden
        self._cache = None

    def encode(self, problem):
        x, preds, succs, order = node_features(problem)
        n = x.shape[0]
        pm, sm = _mean_matrix(preds, n), _mean_matrix(succs, n)
        h = torch.relu(self.embed(x))
        for layer in self.sage:
            h = h + layer(h, pm, sm)                       # residual GraphSAGE
        perm = torch.tensor(order)
        seq = self.attention(h[perm].unsqueeze(0)).squeeze(0)  # topological order
        out = torch.empty_like(seq)
        out[perm] = seq                                     # back to op index order
        return out

    def prepare(self, problem):
        self._cache = self.encode(problem)

    def inputs(self, problem, state, latencies):
        emb = self._cache
        groups = state.schedule["subgraphs"]
        i = state.position
        current = emb[groups[i]].mean(0)
        nxt = emb[groups[i + 1]].mean(0) if i + 1 < len(groups) else torch.zeros(self.hidden)
        local = torch.tensor(features(problem, state, latencies), dtype=torch.float32)
        context = self.norm(torch.cat([current, nxt, emb.mean(0)]))
        return torch.cat([context, local])

    def forward(self, x):
        return self.net(x)

    def value(self, x):
        return self.critic(x).squeeze(-1)
