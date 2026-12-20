"""Raise cortices from birth in a world of three rules. python raise_all.py nights seeds arm [arm ...]
arm: self | none (grows, never sorts) | told (the running rule is given) | stack (never grows)"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
from haara.world import *
from haara.cortex import Colony

if __name__ == "__main__":
    nights, seeds, arms = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]; D = 2000; torch.manual_seed(0); torch.set_num_threads(1); ids = [(a, s) for a in arms for s in range(seeds)]; worlds = {}
    for s in range(seeds):
        rules = make_rules(3, s); g = np.random.default_rng(s + 10 ** 6); z = schedule(D * nights, range(3), g); worlds[s] = rules, (*live(z, rules, g), z)
    with Pool(9) as pool:
        col = Colony([s for _, s in ids], [dict(sort="none" if a == "stack" else a, grow=a != "stack") for a, _ in ids], pool); logs = [[] for _ in ids]; t0 = time.time()
        for d in range(nights):
            acc = [c.day(*(v[d * D:(d + 1) * D] for v in worlds[s][1])) for c, (_, s) in zip(col.lives, ids)]; col.night()
            for c, (a, s), A, log in zip(col.lives, ids, acc, logs):
                R = worlds[s][0]; w = {tuple(v) for v in c.wires.tolist()}; right = sum(bool({(i, int(r[i])), (i, int(r[i]) + S)} & w) for r in R for i in range(S))
                log.append(dict(acc=A, served=right, wires=len(w), wrong=sum(all(j % S != r[i] for r in R) for i, j in w), contexts=len(c.use) - 1))
            print(d + 1, f"{time.time() - t0:.0f}s", {a: [(round(l[-1]["acc"], 2), l[-1]["served"], l[-1]["wires"], l[-1]["contexts"]) for l, (b, _) in zip(logs, ids) if b == a][:4] for a in arms}, flush=True)
    Path("runs").mkdir(exist_ok=True)
    for (a, s), l in zip(ids, logs): json.dump(l, open(f"runs/raise_{a}_{s}.json", "w"))
