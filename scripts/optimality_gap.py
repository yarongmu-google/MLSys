"""Optimality gap on small graphs: exhaustive search over every schedule the shared moves can reach (graphs with <= 8 ops, up to 300k states), vs one greedy pass and the recommended RL policy (M4-merge seed 0, safety rule). Usage: uv run --group rl python scripts/optimality_gap.py"""
import json, sys, time, math
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from evaluator import Evaluator
from scheduling import *
from rl_scheduler.train import load_split, greedy_reference, TRAIN_BENCHMARKS
from rl_scheduler.api import load, schedule

def optimum(p, ev, limit=300000):
    best=None; seen=set(); stack=[initial_state(ev)]
    while stack:
        s=stack.pop(); key=json.dumps([s.schedule['subgraphs'],s.schedule['granularities'],s.position])
        if key in seen: continue
        seen.add(key)
        if len(seen)>limit: return None, len(seen)
        if s.done:
            r=ev.evaluate(s.schedule)
            if r['valid'] and (best is None or r['total_latency']<best): best=r['total_latency']
            continue
        for a in legal_actions(p,s):
            n=apply(p,s,a)
            if a.kind=='keep' or ev.evaluate(n.schedule)['valid']: stack.append(n)
    return best, len(seen)

graphs = [(n,p) for n,p in load_split('validation')+load_split('transfer') if len(p['op_types'])<=8]
graphs += [(f'benchmark/{b}', json.load(open(f'benchmarks/mlsys-2026-{b}.json'))) for b in range(1,25) if b not in TRAIN_BENCHMARKS]
graphs = [(n,p) for n,p in graphs if len(p['op_types'])<=8]
pol = load()
rows=[]
for n,p in graphs:
    ev=Evaluator(p); base=ev.baseline()['evaluation']['total_latency']
    t=time.time(); opt,states=optimum(p,ev)
    if opt is None: print(n,'too big',states); continue
    g=greedy_reference(p,ev)['ratio']; r=schedule(p,pol,evaluator=ev)['speedup']
    rows.append((n,len(p['op_types']),states,opt/base,g,r)); print(n,len(p['op_types']),states,f'opt {opt/base:.3f} greedy {g:.3f} rl {r:.3f}',f'{time.time()-t:.1f}s',flush=True)
gm=lambda v: math.exp(sum(map(math.log,v))/len(v))
print('graphs',len(rows),'geomean opt',round(gm([r[3] for r in rows]),4),'greedy',round(gm([r[4] for r in rows]),4),'rl',round(gm([r[5] for r in rows]),4))
print('greedy optimal on', sum(abs(r[4]-r[3])<1e-6 for r in rows), 'rl optimal on', sum(abs(r[5]-r[3])<1e-6 for r in rows))
print('worst gap greedy', max(r[4]/r[3] for r in rows), 'rl', max(r[5]/r[3] for r in rows))
