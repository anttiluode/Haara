"""SORT: which trials belonged together? Plain NumPy, so that many lives can be sorted on many processor cores.

An evidence record lists, for every trial and every wire into the column that was asked, how much that one wire would
have raised the log probability of the right answer.  e: trial, w: wire, gain: nats, T: number of trials."""
import numpy as np
from .world import S


def smooth(ll, stay, seg=250):
    """Forward-backward with the life cut into segments, smoothed side by side."""
    T, K = ll.shape
    if K == 1: return np.ones((T, 1)), float(ll.sum()), 0.0
    n = -(-T // seg); z = np.zeros((n * seg, K)); z[:T] = ll; z = z.reshape(n, seg, K).transpose(1, 0, 2)
    top = z.max(2, keepdims=True); E = np.exp(z - top); off = (1 - stay) / (K - 1)
    a, b, total = np.empty_like(E), np.ones((n, K)), float(top.sum()); p = np.full((n, K), 1.0 / K)
    for t in range(seg):
        q = p * E[t]; s = q.sum(1, keepdims=True); a[t] = q / s; total += float(np.log(s).sum()); p = a[t] * (stay - off) + off
    g, sw = np.empty_like(E), 0.0
    for t in range(seg - 1, -1, -1):
        q = a[t] * b; g[t] = q / q.sum(1, keepdims=True)
        if t:
            c = b * E[t]; tot = ((a[t - 1] * (stay - off) + off) * c).sum(1); real = slice(None) if (n - 1) * seg + t < T else slice(-1)
            sw += float((1 - (a[t - 1] * c).sum(1) * stay / tot)[real].sum()); b = off * c.sum(1, keepdims=True) + (stay - off) * c; b /= b.max(1, keepdims=True)
    return g.transpose(1, 0, 2).reshape(-1, K)[:T], total, sw


def follow(ll, stay, p):
    """Guess for each trial, made before that trial's answer is seen."""
    T, K = ll.shape; out = np.ones((T, K)); off = (1 - stay) / max(K - 1, 1)
    if K == 1: return out, p
    E = np.exp(ll - ll.max(1, keepdims=True))
    for t in range(T):
        p = p * (stay - off) + off; out[t] = p; p = p * E[t]; p = p / p.sum()
    return out, p


def choose(ev, q, owner):
    """Each context gives every answering column the one wire that saved it most surprise, if any did."""
    use = np.zeros((q.shape[1], len(owner)), bool)
    for k in range(1, q.shape[1]):
        s = np.bincount(ev["w"], q[ev["e"], k] * ev["gain"], len(owner))
        for i in range(S):
            m = np.flatnonzero(owner == i)
            if len(m) and s[m].max() > 4: use[k, m[s[m].argmax()]] = True
    return use


def em(ev, use, stay, steps, owner):
    for i in range(steps + 1):
        ll = np.stack([np.bincount(ev["e"], u[ev["w"]] * ev["gain"], ev["T"]) for u in use], 1); q, total, sw = smooth(ll, stay)
        if i < steps: stay = float(np.clip(1 - (sw + 1) / (ev["T"] + 20), .8, .999)); use = choose(ev, q, owner)
    return use, stay, q, total - 4 * use.sum()


def sort_life(ev, use, stay, owner, how, z, seed):
    """Returns (which wires each context opens, probability of staying in a context, context of every trial)."""
    T, W, g = ev["T"], len(owner), np.random.default_rng(seed)
    if how == "none" or (how == "self" and W < 2): return np.zeros((1, W), bool), stay, np.ones((T, 1))
    if how == "told": q = np.eye(z.max() + 2)[z + 1]; return choose(ev, q, owner), stay, q
    best = em(ev, use, stay, 5, owner)
    for _ in range(4):                                  # is there one more kind of trial than it thought?
        tries = []
        for w in g.choice(W, min(5, W), replace=False):
            m = ev["w"] == w; u = np.zeros(T); u[ev["e"][m]] = ev["gain"][m]; u = np.convolve(u, np.ones(61), "same") * (.2 + best[2][:, 0])
            m = u > max(np.quantile(u, .85), 0); tries.append(em(ev, np.vstack([best[0], choose(ev, np.stack([1. - m, m], 1), owner)[1:]]), best[1], 8, owner))
        t = max(tries, key=lambda b: b[3])
        if t[3] <= best[3] + 5: break
        best = t
    keep = [0] + [k for k in range(1, len(best[0])) if best[0][k].any() and best[2][:, k].sum() > 80]
    return em(ev, best[0][keep], best[1], 2, owner)[:3]
