"""Koti: grow up in world A, live in world B, then come home to A.  Where was the childhood kept?

python koti.py grow seeds            raise each seed twice (ample, forgetful) for 12 nights in A and 12 in B; save them
python koti.py home nights seeds     copy every grown life into the arms below, change one thing, and live on

Arms (copies of the ample life unless named):
  full        nothing changed: home to A
  noreplay    the stored trials of childhood are deleted (the trials of adulthood stay)
  nowires     the wires that served A are cut
  nocontexts  the sorted contexts are forgotten; wires and trials stay
  newweights  the column weights go back to the newborn's; wires, contexts and trials stay
  bare        trials of childhood, A's wires and the contexts all go: only the column weights remain
  away        a third world C instead of home
  forgot      the forgetful life (48 wires, remembers 6 nights) goes home to A
  forgotaway  the forgetful life goes to C"""
import copy, json, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
from haara.world import *
from haara.cortex import Colony
from haara.columns import Columns

D, AGE = 2000, int(__import__("os").environ.get("KOTI_AGE", 12))
KINDS = dict(ample={}, forgetful=dict(budget=48, remember=6 * D))
ARMS = ("full", "noreplay", "nowires", "nocontexts", "newweights", "bare", "away", "forgot", "forgotaway")
CK = Path(__import__("os").environ.get("KOTI_DIR", "runs_koti_grown"))


def worlds(s):
    """Rules 0-2 are A, 3-5 are B (as in move.py), 6-8 are C: sharing no wire with A or B."""
    rules = list(make_rules(6, s + 500)); g = np.random.default_rng(s + 77)
    while len(rules) < 9:
        p = np.full(S, -1); free = set(range(S))
        for i in g.permutation(S):
            ok = [v for v in free if v != i and all(r[i] != v for r in rules)]
            if not ok: break
            p[i] = g.choice(ok); free.discard(p[i])
        if (p >= 0).all(): rules.append(p)
    return np.array(rules)


def has(c, R):
    w = {tuple(v) for v in c.wires.tolist()}; return sum(bool({(i, int(r[i])), (i, int(r[i]) + S)} & w) for r in R for i in range(S))


def note(c, rules, d, acc):
    return dict(day=d, acc=acc, A=has(c, rules[:3]), B=has(c, rules[3:6]), C=has(c, rules[6:]), wires=len(c.wires), contexts=len(c.use) - 1)


def run(col, plan, nights, first, logs, tag):
    t0 = time.time()
    for d in range(nights):
        acc = [c.day(*(v[(first + d) * D:(first + d + 1) * D] for v in w)) for c, (w, _) in zip(col.lives, plan)]; col.night()
        for c, (_, rules), A, log in zip(col.lives, plan, acc, logs): log.append(note(c, rules, first + d + 1 - 2 * AGE, A))
        print(tag, first + d + 1 - 2 * AGE, f"{time.time() - t0:.0f}s", [round(a, 2) for a in acc], flush=True)


def grow(seeds):
    ids = [(k, s) for k in KINDS for s in range(seeds)]; plan = []
    for k, s in ids:
        rules = worlds(s); g = np.random.default_rng([s, 1]); z = np.concatenate([schedule(D * AGE, (0, 1, 2), g), schedule(D * AGE, (3, 4, 5), g)]); plan.append(((*live(z, rules, g), z), rules))
    with Pool(6) as pool:
        col = Colony([s for _, s in ids], [KINDS[k] for k, _ in ids], pool); logs = [[] for _ in ids]; run(col, plan, 2 * AGE, 0, logs, "grow")
    CK.mkdir(exist_ok=True)
    state = {k: (v.detach().cpu(), {n: (t.detach().cpu() if torch.is_tensor(t) else t) for n, t in col.opt.state[v].items()}) for k, v in col.net.p.items()}
    lives = []
    for c in col.lives:
        net, c.net = c.net, None; lives.append(copy.deepcopy(c)); c.net = net
    pickle.dump(dict(ids=ids, state=state, lives=lives, logs=logs), open(CK / "grown.pkl", "wb"))


def home(nights, seeds):
    G = pickle.load(open(CK / "grown.pkl", "rb")); where = {i: n for n, i in enumerate(G["ids"])}
    ids = [(a, s) for a in ARMS for s in range(seeds)]; src = [where[("forgetful" if a.startswith("forgot") else "ample", s)] for a, s in ids]
    with Pool(6) as pool:
        col = Colony([s for _, s in ids], [{}] * len(ids), pool); fresh = Columns([s for _, s in ids])
        with torch.no_grad():
            for k, v in col.net.p.items():
                old, st = G["state"][k]; v.copy_(old[src].to(v.device))
                col.opt.state[v] = {n: (t[src].to(v.device) if torch.is_tensor(t) and t.dim() else t.clone()) for n, t in st.items()}
        plan, logs = [], []
        for n, ((a, s), j) in enumerate(zip(ids, src)):
            c = copy.deepcopy(G["lives"][j]); c.net = col.net.one(n); col.lives[n] = c; rules = worlds(s)
            g = np.random.default_rng([s, 2]); z = np.zeros(D * 2 * AGE, int); z = np.concatenate([z, schedule(D * nights, (6, 7, 8) if a.endswith("away") else (0, 1, 2), g)])
            x, cc, q, y = live(z, rules, g); plan.append(((x, cc, q, y, z), rules))
            Aw = {(i, int(r[i])) for r in rules[:3] for i in range(S)} | {(i, int(r[i]) + S) for r in rules[:3] for i in range(S)}
            if a in ("noreplay", "bare"): c.mem = tuple(v[D * AGE:] for v in c.mem)
            if a in ("nowires", "bare"):
                keep = np.array([tuple(w) not in Aw for w in c.wires.tolist()], bool)
                c.wires, c.use, c.mix = c.wires[keep], c.use[:, keep], c.mix[keep]
            if a in ("nocontexts", "bare"): c.use, c.p = np.zeros((1, len(c.wires)), bool), np.ones(1)
            if a == "newweights":
                with torch.no_grad():
                    for k, v in col.net.p.items():
                        v[n] = fresh.p[k][n].detach()
                        for t in col.opt.state[v].values():
                            if torch.is_tensor(t) and t.dim(): t[n] = 0
            logs.append([dict(G["logs"][j][-1], arm=a, seed=s, start=note(c, rules, 0, None))])
        run(col, plan, nights, 2 * AGE, logs, "home")
    Path("runs").mkdir(exist_ok=True)
    for (a, s), l in zip(ids, logs): json.dump(l, open(f"runs/koti_{a}_{s}.json", "w"))


if __name__ == "__main__":
    torch.manual_seed(0); torch.set_num_threads(1)
    if sys.argv[1] == "grow": grow(int(sys.argv[2]))
    else: home(int(sys.argv[2]), int(sys.argv[3]))
