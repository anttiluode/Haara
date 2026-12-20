"""Grow up with three rules, then move to three others. The computation (symbol plus cue) stays the same; every wire differs.
python move.py age nights_after seeds arm [arm ...]
arm: small (48 wires, one world's worth) | ample (no limit) | forgetful (48 wires, remembers 6 nights) | sealed (no limit, but
no wire grows after the move: only the column weights go on learning)"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
from haara.world import *
from haara.cortex import Colony

D = 2000
KINDS = dict(small=dict(budget=48), ample={}, forgetful=dict(budget=48, remember=6 * D), sealed={})
if __name__ == "__main__":
    age, after, seeds, arms = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; torch.manual_seed(0); torch.set_num_threads(1); ids = [(a, s) for a in arms for s in range(seeds)]; worlds = {}
    for s in range(seeds):
        rules = make_rules(6, s + 500); g = np.random.default_rng([s, age]); z = np.concatenate([schedule(D * age, (0, 1, 2), g), schedule(D * after, (3, 4, 5), g)]); worlds[s] = rules, (*live(z, rules, g), z)
    with Pool(5) as pool:
        col = Colony([s for _, s in ids], [KINDS[a] for a, _ in ids], pool); logs = [[] for _ in ids]; t0 = time.time()
        for d in range(age + after):
            for c, (a, _) in zip(col.lives, ids): c.grow = a != "sealed" or d < age
            acc = [c.day(*(v[d * D:(d + 1) * D] for v in worlds[s][1])) for c, (_, s) in zip(col.lives, ids)]; col.night()
            for c, (a, s), A, log in zip(col.lives, ids, acc, logs):
                w = {tuple(v) for v in c.wires.tolist()}; has = lambda R: sum(bool({(i, int(r[i])), (i, int(r[i]) + S)} & w) for r in R for i in range(S))
                log.append(dict(day=d + 1 - age, acc=A, old=has(worlds[s][0][:3]), new=has(worlds[s][0][3:]), wires=len(w), contexts=len(c.use) - 1))
            print(d + 1 - age, f"{time.time() - t0:.0f}s", {a: [(round(l[-1]["acc"], 2), l[-1]["old"], l[-1]["new"]) for l, (b, _) in zip(logs, ids) if b == a] for a in arms}, flush=True)
    Path("runs").mkdir(exist_ok=True)
    for (a, s), l in zip(ids, logs): json.dump(l, open(f"runs/{'move' if after == 12 else 'long'}_{a}_{age}_{s}.json", "w"))
