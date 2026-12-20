import os, sys, unittest
import numpy as np, torch
from haara.world import *
from haara.columns import Columns, ten, DEV
from haara.cortex import Colony, chance_bar

OLD = os.environ.get("CORTICAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "CorticalTransformer"))


class T(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(os.path.join(OLD, "cortical.py")), "needs CorticalTransformer next door")
    def test_same_equations_as_cortical_transformer(self):
        sys.path.insert(0, OLD); from cortical import Config, CorticalTransformer
        g = np.random.default_rng(0); m = CorticalTransformer(Config(rows=4, cols=4, topology="stack"), V + 2, V, 3); net = Columns([1])
        for k, v in net.p.items(): v.data = torch.tensor(m.params[k].data, dtype=torch.float32, device=DEV).view_as(v)
        x, c = g.integers(V, size=(6, S)), g.integers(2, size=(6, S)); d = np.zeros((6, N, V + 2), np.float32); d[:, :S, :V] = np.eye(V)[x]; d[:, S:, V:] = np.eye(2)[c]
        far = np.array([g.choice([j for j in range(N) if j % S != i]) for i in range(S)]); far[3] = -1
        for i in np.flatnonzero(far >= 0): m.adj[i + S, far[i]] = True
        for col in range(S):
            read = np.zeros((6, N), np.float32); read[:, S + col] = 1; out = net(ten(x)[None], ten(c)[None], ten(np.full((1, 6), col)), ten(np.tile(far, (1, 6, 1))))[0]
            np.testing.assert_allclose(out.detach().cpu().numpy(), m.forward(d, read).data, atol=3e-4)

    def test_luck_rarely_beats_the_bar(self):
        g = np.random.default_rng(1)
        for df in (16, 60): self.assertLess((g.chisquare(df, (400, S * N)).max(1) > chance_bar(df, S * N)).mean(), .12)

    def test_no_wires_when_answers_are_random(self):
        g = np.random.default_rng(2); z = np.zeros(4000, int); x, c, a, y = live(z, make_rules(1, 2), g); k = Colony([2], [{}], steps=5)
        k.lives[0].day(x, c, a, g.integers(V, size=4000), z); k.night(); self.assertLessEqual(len(k.lives[0].wires), 1)

    def test_budget_is_kept(self):
        g = np.random.default_rng(3); z = np.zeros(4000, int); k = Colony([3], [dict(budget=6)], steps=5); k.lives[0].day(*live(z, make_rules(1, 3), g), z); k.night()
        self.assertEqual(len(k.lives[0].wires), 6)

    def test_lives_in_a_colony_do_not_touch(self):
        net = Columns([5, 6, 7]); g = np.random.default_rng(0); v = [ten(g.integers(n, size=s)) for n, s in ((V, (3, 9, S)), (2, (3, 9, S)), (S, (3, 9)), (N, (3, 9, S)))]
        net(*v)[1].sum().backward(); self.assertTrue(all(p.grad[0].abs().sum() == 0 == p.grad[2].abs().sum() and p.grad[1].abs().sum() > 0 for p in net.p.values()))
        torch.testing.assert_close(net(*v)[2:], net.one(2)(*(u[2:] for u in v)), atol=1e-4, rtol=1e-4)

    def test_rules_never_share_a_wire(self):
        r = make_rules(6, 4); self.assertTrue(all((r[i] != r[j]).all() for i in range(6) for j in range(i)))


if __name__ == "__main__":
    unittest.main()
