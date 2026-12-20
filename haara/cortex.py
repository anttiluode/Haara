"""One life.

Day    a question arrives, the cortex answers, then it learns the right answer. It is guessing which rule is
       running from how well each context would have answered the questions before this one.
Night  it replays its life:
         SORT   which trials belonged together? (hidden Markov model; context 0 = "nothing I know")
         SPROUT what still goes wrong at a column: which other column's activity matches that error?
         LEARN  the shared column weights are trained on replayed trials, by ordinary backpropagation
         PRUNE  a wire is worth the surprise it saved over the remembered life; the budget keeps the best
A context lets each answering column listen to at most one extra wire."""
import numpy as np, torch
import torch.nn.functional as F
from .columns import Columns, DEV, ten
from .sort import follow, sort_life
from .world import N, S, V

CHUNK = 16000


def chance_bar(df, tests):
    """Chi-square level beaten by luck about once in twenty nights (Wilson-Hilferty)."""
    z = np.sqrt(2 * np.log(tests * 20)); return df * (1 - 2 / (9 * df) + z * np.sqrt(2 / (9 * df))) ** 3


class Cortex:
    def __init__(self, net, budget=10 ** 6, sort="self", remember=None, seed=0, grow=True):
        self.net = net; self.g = np.random.default_rng(seed + 9)
        self.budget, self.sort, self.remember, self.grow = budget, sort, remember, grow
        self.wires = np.empty((0, 2), int)                  # (answering column 0-15, sender 0-31)
        self.use = np.zeros((1, 0), bool)                   # which wires each context opens; row 0 stays empty
        self.mix = np.empty(0)                              # unsorted trials: how often each wire is the right one
        self.stay, self.p, self.mem = .95, np.ones(1), None

    # ---------------------------------------------------------------- running the columns
    def _gates(self, rows):
        """rows (B,W) bool -> the sender each answering column listens to, or -1."""
        far = np.full((len(rows), S), -1); b, w = np.nonzero(rows); far[b, self.wires[w, 0]] = self.wires[w, 1]
        return torch.as_tensor(far, device=DEV)

    @torch.no_grad()
    def _answer(self, t, rows, stacks=5):
        """Probability of each answer on trials t (indices into memory), each with its own open wires."""
        x, c, a, _, _ = self.mem; out = []
        for i in range(0, len(t), CHUNK):
            j = t[i:i + CHUNK]; o = self.net(ten(x[j])[None], ten(c[j])[None], ten(a[j])[None], self._gates(rows[i:i + CHUNK])[None], stacks)[0]; out.append(o.softmax(-1).cpu().numpy())
        return .98 * np.concatenate(out) + .02 / V if out else np.empty((0, V))

    def _evidence(self, t):
        """For trials t: log probability of the truth with the stack alone, and what each single wire into the asked column adds."""
        _, _, a, y, _ = self.mem; W = len(self.wires); none = self._answer(t, np.zeros((len(t), W), bool), 1); base = np.log(none[np.arange(len(t)), y[t]])
        e, w = np.nonzero(a[t][:, None] == self.wires[None, :, 0]) if W else (np.empty(0, int),) * 2
        rows = np.zeros((len(e), W), bool); rows[np.arange(len(e)), w] = True; pr = self._answer(t[e], rows, 2)
        return dict(none=none, base=base, e=e, w=w, pr=pr, gain=np.log(pr[np.arange(len(e)), y[t[e]]]) - base[e], T=len(t))

    def _unsorted(self, ev):
        """Answer of "nothing I know": every wire into the asked column votes with its usual reliability."""
        left = 1 - np.bincount(ev["e"], self.mix[ev["w"]], ev["T"]); P = left[:, None] * ev["none"]; np.add.at(P, ev["e"], self.mix[ev["w"]][:, None] * ev["pr"]); return P

    # ---------------------------------------------------------------- day
    def day(self, x, c, a, y, z):
        """Returns the share of questions answered right."""
        new = (x, c, a, y, z); old = 0 if self.mem is None else len(self.mem[0])
        self.mem = new if self.mem is None else tuple(np.concatenate(q) for q in zip(self.mem, new))
        t = np.arange(old, old + len(x)); K = len(self.use); P = np.empty((K, len(t), V)); P[0] = self._unsorted(self._evidence(t))
        for k in range(1, K):
            P[k] = self._answer(t, np.repeat(self.use[k:k + 1], len(t), 0)); free = self._table()[k, a] < 0; P[k, free] = P[0, free]
        if self.sort == "told": q = np.zeros((len(t), K)); q[np.arange(len(t)), np.where(z + 1 < K, z + 1, 0)] = 1
        else: q, self.p = follow(np.log(P[:, np.arange(len(t)), y]).T, self.stay, self.p)
        right = (np.einsum("tk,ktv->tv", q, P).argmax(1) == y).mean()
        if self.remember and len(self.mem[0]) > self.remember: self.mem = tuple(v[-self.remember:] for v in self.mem)
        return float(right)

    # ---------------------------------------------------------------- night
    def _job(self, ev):
        """What sorting needs, small enough to hand to another processor core."""
        return {k: ev[k] for k in ("e", "w", "gain", "T")}, self.use, self.stay, self.wires[:, 0], self.sort, self.mem[4], int(self.g.integers(2 ** 31))

    def _table(self):
        """The sender each answering column (second axis) listens to in each context (first axis), or -1."""
        far = np.full((len(self.use), S), -1); b, w = np.nonzero(self.use); far[b, self.wires[w, 0]] = self.wires[w, 1]
        return far

    def _open_question(self, q):
        """Chance that a trial has no wire of its own yet: it was not sorted, or its context has none at the asked column."""
        return (q * (self._table()[:, self.mem[2]] < 0).T).sum(1)

    def _fit_mix(self, ev, q):
        """Among trials without a wire of their own, how often is each wire the right one to listen to?"""
        W = len(self.wires); self.mix = np.full(W, .5) / np.maximum(np.bincount(self.wires[:, 0], minlength=S)[self.wires[:, 0]], 1) if W else np.empty(0)
        free = self._open_question(q); n = np.bincount(self.mem[2], free, S) + 1
        for _ in range(12 if W else 0):
            r = self.mix[ev["w"]] * np.exp(ev["gain"]); left = 1 - np.bincount(ev["e"], self.mix[ev["w"]], ev["T"]); r /= (left + np.bincount(ev["e"], r, ev["T"]))[ev["e"]]
            self.mix = .98 * np.bincount(ev["w"], r * free[ev["e"]], W) / n[self.wires[:, 0]]

    def _sprout(self, ev, q):
        """Residual matching: at each answering column, how well does each other column's activity predict what went wrong?"""
        x, c, a, y, _ = self.mem; T = len(a); t = np.arange(T)[-40000:]; states = []
        with torch.no_grad():
            for i in range(0, len(t), 4000):            # every stack on its own
                j = t[i:i + 4000]; o = torch.zeros(1, len(j) * S, 1, device=DEV); h = self.net.settle(ten(x[j]).reshape(1, -1, 1), ten(c[j]).reshape(1, -1, 1), o, o)
                states.append(h.view(len(j), S, 2, -1).transpose(1, 2).reshape(len(j), N, -1).cpu().numpy())
        X = np.concatenate(states); hard = q.argmax(1); P = self._unsorted(ev); have = {tuple(w) for w in self.wires.tolist()}; new = []
        for k in range(q.shape[1]):
            for i in range(S):
                if k and (self.use[k] & (self.wires[:, 0] == i)).any(): continue     # this context already has a wire here
                m = t[(hard[t] == k) & (a[t] == i)]
                if len(m) < 25: continue
                E = np.eye(V)[y[m]] - (P[m] if k == 0 else ev["none"][m]); E = E - E.mean(0); Z = X[m - t[0]].transpose(1, 0, 2); Z = Z - Z.mean(1, keepdims=True)
                v, U = np.linalg.eigh(Z.transpose(0, 2, 1) @ Z); ok = v > .0025 * np.maximum(v[:, -1:], 1e-3)
                R = (((Z @ U).transpose(0, 2, 1) @ E) ** 2).sum(-1) / np.maximum(v, 1e-9) * ok
                stat = R.sum(1) / (E ** 2).mean(0).sum() * (V - 1); score = stat / chance_bar(np.maximum(ok.sum(1) * (V - 1), 1), S * N); score[[i, i + S]] = 0
                score[[j for j in range(N) if (i, j) in have]] = 0; j = int(score.argmax())
                if score[j] > 1: new.append((i, j)); have.add((i, j))
        if new:
            self.wires = np.vstack([self.wires, new]); self.use = np.hstack([self.use, np.zeros((len(self.use), len(new)), bool)])

    def _lessons(self, ev, q, steps, size):
        """Replayed trials to practise on, and which wires are open in each."""
        x, c, a, y, _ = self.mem; T, W = len(a), len(self.wires); n = steps * size; t = self.g.integers(T, size=n)
        k = (self.g.random(n)[:, None] > q.cumsum(1)[t]).sum(1).clip(0, q.shape[1] - 1)
        far = self._table()[k]
        alone = (self.g.random(n) < 1 / 3); mine = far[np.arange(n), a[t]]; far[alone] = -1; far[alone, a[t[alone]]] = mine[alone]
        if W:                                               # trials without a wire of their own practise on one likely wire
            r = self.mix[ev["w"]] * np.exp(ev["gain"]); left = 1 - np.bincount(ev["e"], self.mix[ev["w"]], ev["T"]); r /= (left + np.bincount(ev["e"], r, T))[ev["e"]]
            run = np.r_[0, np.cumsum(r)]; start = np.searchsorted(ev["e"], np.arange(T + 1)); u = np.flatnonzero(mine < 0)
            hit = np.searchsorted(run, run[start[t[u]]] + self.g.random(len(u)), "right") - 1; ok = hit < start[t[u] + 1]; u, hit = u[ok], hit[ok]
            far[u, a[t[u]]] = self.wires[ev["w"][hit], 1]
        return [v.reshape(steps, size, *v.shape[1:]) for v in (x[t], c[t], a[t], y[t], far)]

    def _prune(self, ev, q):
        W = len(self.wires)
        if not W: return
        e, w, G = ev["e"], ev["w"], np.exp(ev["gain"]); left = 1 - np.bincount(e, self.mix[w], ev["T"]); full = left + np.bincount(e, self.mix[w] * G, ev["T"])
        without = full[e] - self.mix[w] * G + self.mix[w]; worth = np.bincount(w, self._open_question(q)[e] * np.log(full[e] / np.maximum(without, 1e-9)), W)
        for k in range(1, q.shape[1]): worth += self.use[k] * np.bincount(w, q[e, k] * ev["gain"], W)
        age = getattr(self, "seen", {}); now = {tuple(v): age.get(tuple(v), 0) + 1 for v in self.wires.tolist()}; self.seen = now
        young = np.array([now[tuple(v)] < 6 for v in self.wires.tolist()])     # a useless wire is dropped after six nights; the budget spares nobody
        order = np.argsort(-worth); keep = np.zeros(W, bool); keep[order[:self.budget]] = True; keep &= (worth > 4) | young
        self.wires, self.use, self.mix, self.worth = self.wires[keep], self.use[:, keep], self.mix[keep], worth[keep]


class Colony:
    """Several lives raised side by side. They share nothing but the hardware."""
    def __init__(self, seeds, kinds, pool=None, steps=600, size=256):
        self.net = Columns(seeds); self.opt = torch.optim.Adam(self.net.p.values(), lr=3e-3); self.pool, self.steps, self.size = pool, steps, size
        self.lives = [Cortex(self.net.one(i), seed=s, **k) for i, (s, k) in enumerate(zip(seeds, kinds))]

    def _sort(self, evs):
        jobs = [c._job(e) for c, e in zip(self.lives, evs)]; out = self.pool.starmap(sort_life, jobs, 1) if self.pool else [sort_life(*j) for j in jobs]
        for c, (use, stay, _) in zip(self.lives, out): c.use, c.stay = use, stay
        return [q for _, _, q in out]

    def night(self):
        look = lambda: [c._evidence(np.arange(len(c.mem[0]))) for c in self.lives]
        evs = look(); qs = self._sort(evs)
        for c, e, q in zip(self.lives, evs, qs):
            if c.grow: c._sprout(e, q)
        evs = look(); lessons = []
        for c, e, q in zip(self.lives, evs, qs): c._fit_mix(e, q); lessons.append(c._lessons(e, q, self.steps, self.size))
        x, c, a, y, far = (ten(np.stack(v, 1)) for v in zip(*lessons)); P = list(self.net.p.values())
        for i in range(self.steps):
            o = self.net(x[i], c[i], a[i], far[i]); loss = F.cross_entropy(o.reshape(-1, V), y[i].reshape(-1), reduction="sum") / self.size
            self.opt.zero_grad(); loss.backward(); norm = sum(p.grad.pow(2).flatten(1).sum(1) for p in P).sqrt(); f = (1 / (norm + 1e-6)).clamp(max=1)
            for p in P: p.grad *= f.view(-1, *[1] * (p.dim() - 1))
            self.opt.step()
        evs = look(); qs = self._sort(evs)
        for c, e, q in zip(self.lives, evs, qs): c._fit_mix(e, q); c._prune(e, q); c.p = q[-1].copy()
