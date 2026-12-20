"""Every number in the README, from the saved lives."""
import json, glob, numpy as np
load = lambda p: [json.load(open(f)) for f in sorted(glob.glob(p))]
for a in ("self", "none", "told"):
    R = load(f"runs/raise_{a}_?.json"); f = lambda k: np.array([[l[k] for l in r] for r in R])
    print(a, len(R), "right", f("acc").mean(0).round(2).tolist(), "last 3", f("acc")[:, -3:].mean().round(3), "served", f("served").mean(0).round(0).astype(int).tolist(), "wrong wires", f("wrong")[:, -1].tolist(), "contexts", f("contexts")[:, -1].tolist())
for kind in ("move", "long"):
    for a in ("small", "ample", "forgetful", "sealed"):
        for g in (0, 4, 8, 12):
            R = load(f"runs/{kind}_{a}_{g}_?.json")
            if not R: continue
            f = lambda k: np.array([[l[k] for l in r[g:]] for r in R]); half = [next((i + 1 for i, v in enumerate(r) if v >= 24), None) for r in f("new")]
            print(kind, a, g, len(R), "| right", f("acc").mean(0).round(2).tolist(), "| new", f("new").mean(0).round(0).astype(int).tolist(), "each", f("new")[:, -1].tolist(), "| old", f("old")[:, -1].tolist(), "| half at", half)
