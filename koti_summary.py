"""Every Koti number in the README, from the saved lives."""
import json, glob, numpy as np
from koti import ARMS
for a in ARMS:
    R = [json.load(open(f)) for f in sorted(glob.glob(f"runs/koti_{a}_?.json"))]
    if not R: continue
    acc = np.array([[l["acc"] for l in r[1:]] for r in R]); key = "C" if a.endswith("away") else "A"; w = np.array([[l[key] for l in r[1:]] for r in R])
    to90 = [next((i + 1 for i, v in enumerate(x) if v >= .9), None) for x in acc]
    print(f"{a:11s} n={len(R)} adult {np.mean([r[0]['acc'] for r in R]):.2f} | start: {key} wires {[r[0]['start'][key] for r in R]} contexts {[r[0]['start']['contexts'] for r in R]}"
          f" | right {acc.mean(0).round(2).tolist()} | {key} wires {w.mean(0).round(0).astype(int).tolist()} | first night at 90% {to90}")
