import json, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, GRAY, INK, MUTE, GRID = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE})
def acc(a): return 100 * np.array([[l["acc"] for l in json.load(open(p))[1:]] for p in sorted(glob.glob(f"runs/koti_{a}_?.json"))]).mean(0)
fig, (A, B) = plt.subplots(1, 2, figsize=(11, 5.6), layout="constrained"); t = np.arange(1, 9)
for arm, c, ls, name in (("full", AQUA, "-", "nothing taken (and: old trials deleted)"), ("nocontexts", BLUE, "-", "contexts forgotten"), ("newweights", ORANGE, "-", "column weights back to newborn's"), ("away", GRAY, "--", "not home: a third world")):
    A.plot(t, acc(arm), color=c, lw=2.4, ls=ls, label=name)
A.set_title("Home after 12 nights away: take one thing out\n(ample life, six lives each)", loc="left", fontsize=11); A.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.16))
for arm, c, ls, name in (("nowires", BLUE, "-", "A's wires cut, old trials kept"), ("bare", ORANGE, "-", "wires, trials and contexts gone"), ("forgot", AQUA, "-", "forgetful life, home"), ("forgotaway", AQUA, ":", "forgetful life, third world"), ("away", GRAY, "--", "ample life, third world")):
    B.plot(t, acc(arm), color=c, lw=2.4, ls=ls, label=name)
B.set_title("When the wires are gone: is there any saving?", loc="left", fontsize=11); B.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.16))
for x in (A, B):
    x.axhline(20, color="#b5b5b5", lw=1, ls=(0, (4, 3))); x.text(8, 16.5, "guessing", ha="right", va="top", fontsize=8.5, color=MUTE)
    x.set(xlabel="day home (day 1 is before any night)", ylabel="questions answered right, %", ylim=(0, 101), xlim=(1, 8)); x.grid(axis="y", color=GRID, lw=.8); x.set_axisbelow(True); x.tick_params(length=0)
    for s in ("top", "right", "left"): x.spines[s].set_visible(False)
    x.spines["bottom"].set_color("#bbbbbb")
fig.savefig("koti.png", dpi=140)
