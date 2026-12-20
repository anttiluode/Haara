"""CorticalTransformer's column equations (compatibility, competitive gain, value mixing, SwiGLU recoding, descending
query), in PyTorch, with two additions: which wires are open may differ from trial to trial, and many separate networks run side by side
(first axis) so that many lives can be raised at once. They never mix."""
import os
import numpy as np, torch
import torch.nn.functional as F
from .world import N, S, V

DEV = os.environ.get("HAARA_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

def times(t, w):
    """t (L,...,a) times w (L,a,b)."""
    return (t.reshape(len(t), -1, t.shape[-1]) @ w).view(*t.shape[:-1], w.shape[-1])


class Columns:
    def __init__(self, seeds, width=24, heads=2, steps=4):
        d = width; self.d, self.h, self.steps = d, heads, steps; made = []
        for seed in seeds:
            g = np.random.default_rng(seed); w = lambda a, b, s=1.: g.normal(0, s / np.sqrt(a), (a, b))
            made.append(dict(embed=w(V + 2, d), q=w(d, d), k=w(d, d), v=w(d, d), feedback_q=w(d, d), mix=w(d, d, .7), gate=w(d, 2 * d), up=w(d, 2 * d),
                             down=w(2 * d, d, .7), readout=w(d, V), bias=np.zeros((1, V))))
        self.p = {k: torch.tensor(np.stack([m[k] for m in made]), dtype=torch.float32, device=DEV, requires_grad=True) for k in made[0]}

    def one(self, i):
        """Network i alone, sharing its weights."""
        c = object.__new__(Columns); c.d, c.h, c.steps = self.d, self.h, self.steps; c.p = {k: v[i:i + 1].detach() for k, v in self.p.items()}
        return c

    def __call__(self, x, c, asked, far, stacks=5):
        """x, c: symbols and cues (L,B,16). asked (L,B). far (L,B,16): the one long-wire sender (0-31) each answering
        column listens to, or -1. Returns the asked column's answer (L,B,V).

        In four settling steps a column can only be reached along a chain: its own stack, the stack its long wire comes
        from, the stack THAT one listens to, and so on, five stacks at most. Only those are computed; the answer is the
        same as running all 32 columns. stacks=2 opens the asked column's wire alone."""
        at, wire, high = [asked], [], []
        for i in range(stacks):
            e = far.gather(2, at[-1][..., None])[..., 0] if i < stacks - 1 else torch.full_like(asked, -1); wire.append(e >= 0); high.append(e >= S)
            if i < stacks - 1: at.append(e.clamp(min=0) % S)
        at, wire, high = torch.stack(at, 2), torch.stack(wire, 2).float(), torch.stack(high, 2).float()
        return times(self.settle(x.gather(2, at), c.gather(2, at), wire, high)[:, :, 0, 1], self.p["readout"]) + self.p["bias"]

    def settle(self, x, c, wire, high):
        """Chains of stacks (L,B,C). Each stack is [sensory, answering]; stack i's answering column also listens to stack i+1."""
        p, h, (L, B, C) = self.p, self.h, x.shape; hd = self.d // h; rms = lambda t: t / (t.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        pick = lambda i: p["embed"].gather(1, i.reshape(L, -1, 1).expand(-1, -1, self.d)).view(L, B, C, self.d)
        start = s = torch.stack([pick(x), pick(V + c)], 3); hi = high[..., None]; one = torch.ones(L, B, C, 2, device=DEV)
        open_ = torch.stack([one, one, torch.stack([torch.zeros_like(wire), wire], 3)], 4)[..., None, None]
        def bonds(t):
            n = torch.roll(t, -1, 2); n = n[:, :, :, 0] * (1 - hi) + n[:, :, :, 1] * hi
            return torch.stack([t, t.flip(3), n[:, :, :, None].expand_as(t)], 4).view(L, B, C, 2, 3, h, hd)
        up = torch.tensor([1., 0.], device=DEV)[:, None]
        for _ in range(self.steps):
            y = rms(s); q = (times(y, p["q"]) + times(y.flip(3) * up, p["feedback_q"])).view(L, B, C, 2, 1, h, hd)
            r = F.softplus((q * bonds(times(y, p["k"]))).sum(-1, keepdim=True) / hd ** .5 - 1) * open_
            z = s + .5 * times(((r / (r.sum(4, keepdim=True) + 1)) * bonds(times(y, p["v"]))).sum(4).reshape(L, B, C, 2, self.d), p["mix"])
            y = rms(z); z = z + .5 * times(F.silu(times(y, p["gate"])) * times(y, p["up"]), p["down"]); s = .85 * z + .15 * start
        return rms(s)


def ten(v):
    return torch.as_tensor(v, device=DEV)
