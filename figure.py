import json, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, INK, MUTE, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE})
def acc(pat, skip=0): return 100 * np.array([[l["acc"] for l in json.load(open(p))[skip:]] for p in sorted(glob.glob(pat))])
fig, (A, B, C) = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained"); t = np.arange(1, 13)
for arm, c, name in (("told", AQUA, "told the rule"), ("self", BLUE, "works the rules out"), ("none", ORANGE, "never sorts")):
    R = acc(f"runs/raise_{arm}_?.json"); A.plot(t, R.T, color=c, lw=.7, alpha=.3); A.plot(t, R.mean(0), color=c, lw=2.4, label=name)
A.set_title("Growing up: wires grown from its own mistakes\n(thin lines: eight single lives)", loc="left", fontsize=11); A.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .68))
for age, c in ((0, "#84b9f3"), (4, "#519ced"), (8, "#2370cd"), (12, "#0e3d7e")): B.plot(t, acc(f"runs/move_small_{age}_?.json", age).mean(0), color=c, lw=2.4, label=str(age))
B.set_title("Moved to new rules: the older, the slower\n(room for one world's wires)", loc="left", fontsize=11); B.legend(frameon=False, title="nights old at the move", loc="upper left", bbox_to_anchor=(-.01, 1.03))
for arm, c, name in (("ample", AQUA, "room for both worlds"), ("forgetful", BLUE, "small, but forgets"), ("small", ORANGE, "small, remembers everything"), ("sealed", "#8a8a8a", "no new wires, only retraining")):
    C.plot(t, acc(f"runs/move_{arm}_12_?.json", 12).mean(0), color=c, lw=2.4, label=name)
C.set_title("All moved at 12 nights old:\nwhat decides whether it recovers", loc="left", fontsize=11); C.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .6))
for x, l in ((A, "nights lived (2,000 questions each)"), (B, "nights in the new world"), (C, "nights in the new world")):
    x.axhline(20, color="#b5b5b5", lw=1, ls=(0, (4, 3))); x.text(12, 16.5, "guessing", ha="right", va="top", fontsize=8.5, color=MUTE)
    x.set(xlabel=l, ylabel="questions answered right, %", ylim=(0, 101), xlim=(1, 12), xticks=range(2, 13, 2)); x.grid(axis="y", color=GRID, lw=.8); x.set_axisbelow(True); x.tick_params(length=0)
    for s in ("top", "right", "left"): x.spines[s].set_visible(False)
    x.spines["bottom"].set_color("#bbbbbb")
fig.savefig("figure.png", dpi=140)
