"""Thirty-two columns: a 4x4 sensory sheet (0-15) under a 4x4 answering sheet (16-31).

Every trial each sensory column is shown one of five symbols and each answering column a cue, 0 or 1.
One answering column is asked. The right answer is the symbol under SOME OTHER column, plus the cue, modulo five.
Which other column depends on the hidden rule, and the rule changes without notice. So the computation
is the same everywhere and for ever, but every rule needs sixteen long wires of its own."""
import numpy as np

S, N, V, DWELL = 16, 32, 5, 40


def make_rules(count, seed):
    """rule[k][i]: the sensory column that answering column i needs. Never its own stack, never shared."""
    g, rules = np.random.default_rng(seed), []
    while len(rules) < count:
        p = g.permutation(S)
        if (p != np.arange(S)).all() and all((p != q).all() for q in rules): rules.append(p)
    return np.array(rules)


def schedule(T, allowed, g):
    z = np.empty(T, int); k = int(g.choice(allowed))
    for t in range(T):
        if len(allowed) > 1 and g.random() < 1 / DWELL: k = int(g.choice([a for a in allowed if a != k]))
        z[t] = k
    return z


def live(z, rules, g):
    """symbols (T,16), cues (T,16), asked column (T,), right answer (T,)"""
    T = len(z); x, c, a = g.integers(V, size=(T, S)), g.integers(2, size=(T, S)), g.integers(S, size=T); t = np.arange(T)
    return x, c, a, (x[t, rules[z, a]] + c[t, a]) % V
