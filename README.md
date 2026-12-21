# Haara

*Finnish: branch.*

**A CorticalTransformer born without long wires. It grows them from its own mistakes, works out for itself that the rules keep changing, and gets harder to rewire the longer it has lived.**

![Growing up, moving, and what decides recovery](figure.png)

## Where it comes from

[CorticalTransformer](https://github.com/anttiluode/CorticalTransformer) has attention columns on a lattice fixed by hand.
[Luotain2](https://github.com/anttiluode/Luotain2) reads a missing connection out of what went wrong.
[Verso](https://github.com/anttiluode/Verso) did that per hidden rule, on a budget, and developed a critical period, but its columns only predicted.
Here the columns answer questions.

## The world

A 4×4 sheet of sensory columns under a 4×4 sheet of answering columns. At birth each column is wired only to its partner above or below.

Every trial shows each sensory column one of five symbols and each answering column a cue, 0 or 1. One answering column is asked. The right answer is
**the symbol under some other column, plus the cue, modulo five**. Which other column depends on a hidden rule that changes about every 40 trials without
notice. The sum is always the same skill, but each rule needs 16 wires of its own.

## How it lives

| | |
|---|---|
| **Day** | it answers 2,000 questions, guessing from past mistakes which rule is running, and is told each right answer afterwards |
| **Night: sort** | it replays its life and asks which trials belonged together |
| **Night: sprout** | where a column still goes wrong, it asks which other column's activity matches the error |
| **Night: learn** | the column weights, shared by all columns, train on replayed trials by backpropagation |
| **Night: prune** | a wire is worth the surprise it saved over the remembered life; the budget keeps the best |

It is never told the rules, how many there are, or when they change. The column equations are CorticalTransformer's, and a test checks them against that repository.

## Results (20 December 2026)

**Growing up.** Three rules, 48 wires, eight lives of 12 nights. Guessing gives 20%.

| | right on night 4 | average of last three nights |
|---|---:|---:|
| grows wires, never sorts | 45% | 52% |
| **grows wires, works the rules out** | **56%** | **95%** |
| told which rule is running | 97% | 99% |

All eight found a wire for every connection the rules need, and kept no wrong ones. Six ended with exactly three contexts; two had split a rule and ended with four and five.

**Moving.** Then three other rules take over. The skill is the same, but none of the old connections help. Questions right on the 12th night after the move, average of six lives:

| nights old at the move | 48 wires, remembers everything | room for both worlds | 48 wires, remembers 6 nights | no new wires, weights still learn |
|---:|---:|---:|---:|---:|
| 0 | 95% | 95% | 95% | |
| 4 | 95% | 95% | 96% | 20% |
| 8 | 93% | 95% | 96% | 20% |
| 12 | **42%** | 95% | 96% | 20% |

- **The older it is, the longer it stays lost.** With a small budget and a full memory, half of the new wires were in place after 3 to 4 nights in a newborn, 5 nights
  when moved at 4, 8 to 9 when moved at 8, and about 12 when moved at 12. Relearning takes about as long as the life already lived.
- **That is what simple bookkeeping predicts:** an old wire has a lifetime of usefulness behind it, and a new one has to earn more. In Verso it took about twice as long.
- **It is not age.** With room for both worlds, or with a shorter memory, cortices moved at 12 nights had half the new wires in 3 to 4 nights, like newborns.
- **Retraining did not replace wiring.** Without new wires, a cortex that already knew the skill stayed at guessing.

## Koti: coming home (21 December 2026)

Where is a childhood kept? Twelve lives grew up 12 nights in world A and lived 12 nights in world B: six with room for every wire, six with 48 wires and 6 nights of memory. Each was then copied into the arms below, given one change, and sent home to A (or on to a third world C) for 8 nights. Day 1 is the first day home, before any night. Predictions are in [KOTI_PREDICTIONS.md](KOTI_PREDICTIONS.md), written before the run.

![Koti](koti.png)

| change made before going home | right on day 1 | day 3 | first day at 90% (six lives) |
|---|---:|---:|---|
| nothing | 95% | 94% | 1 1 1 1 1 1 |
| childhood trials deleted | 95% | 94% | 1 1 1 1 1 1 |
| contexts forgotten | 20% | 94% | 2 3 2 3 2 2 |
| column weights back to the newborn's | 20% | 78% | 4 3 3 4 – 3 |
| A's wires cut | 20% | 57% | 4 4 4 4 4 5 |
| wires, childhood trials and contexts all gone | 19% | 34% | 5 4 5 5 4 5 |
| not home: third world C | 20% | 26% | 5 5 5 6 6 5 |
| forgetful life, home | 20% | 20% | 5 6 5 5 5 5 |
| forgetful life, third world | 21% | 21% | 5 5 6 6 6 5 |

(– : not within 8 days; that life ended at 69%.)

- **The childhood is in the wires and the contexts, not in the stored trials.** Deleting every trial of childhood changed nothing: the first day home was already at 95%, and that day's trials were enough to keep A's wires from being pruned.
- **Contexts are cheap to rebuild.** Without them, no wire opens and it guesses on day 1, but one night of sorting the existing wires brings it back.
- **The skill and the wiring are separate, both ways.** After moving (above), wires were missing and the skill was intact. Here, with newborn column weights, every wire is in place and the cortex still answers at chance. It loses 8 of A's 48 wires on the first night, because with no skill they save nothing, and regrows them. It is the only arm still below the others after 8 days (85–90%): the arithmetic is slower to relearn than wires.
- **Old trials help regrow wires.** With A's wires cut but its trials kept, 90% came in 4 days, against 5–6 for a new world.
- **Forgotten is forgotten.** The forgetful life had pruned A and forgotten its trials. Going home was exactly as slow as going somewhere new. No hidden saving was left in the column weights.
- The bare arm (only weights and B's wires left) was a day faster than "third world C". That is not a saving: the forgetful pair shows none. More likely the ample life going to C is slowed by its 96 old wires and 6–9 contexts, which the bare arm had shed. I did not run "bare, then C" to check this.

Prediction scorecard: right on the full, trial-deletion, wires-cut, forgetful and third-world arms. Contexts did matter more than predicted: guessing on day 1, not a dip. Newborn weights were not the slowest to start, but they were the slowest to finish. The bare arm was predicted to match C, and it was faster, for the reason above.

## Limits

- The window follows from a pruning rule I chose, "keep the wires with the most lifetime value". No age or clock is in the code, but this rule is.
- In each context, a column may listen to at most one long wire. That suits this world. It also leaves the cortex without new wires few ways round, so that control is strict.
- Sorting is a hidden Markov model and sprouting is a statistical test. They are tools around the columns, not something the columns learned to do.
- Night replay uses exact records of past trials.
- There is one skill, five symbols, no sensor noise, and the right answer is always given.
- Growing connections where the error points is an established idea in sparse network training. I have not searched for this combination.
- It is inspired by cortical development, and is not evidence about it.

Wires may come from the sensory column or from the answering column above it, since both carry the symbol. Either counts as right.

Two faults were fixed before the results above: one control never practised its new wires, and an early version was too slow to repeat. All results come from the final code.

## Run

A graphics card helps. CorticalTransformer is needed only for one test, in a neighbouring folder.

```bat
python3.13 -m unittest -v test_haara
python3.13 raise_all.py 12 8 self none told
python3.13 move.py 12 12 6 small ample forgetful sealed
python3.13 summary.py
python3.13 figure.py
python3.13 koti.py grow 6
python3.13 koti.py home 8 6
python3.13 koti_summary.py
python3.13 koti_figure.py
```

Koti saves the grown lives (about 100 MB, not in git) to `runs_koti_grown/` and branches every arm from them. Growing takes about 15 minutes on an RTX 3060, and the 54 lives at home about 40.

`summary.py` prints the numbers above from the saved lives in `runs/`. The eight lives take about nine minutes on an RTX 3060, and all the moves about an hour.

*Built by Claude (Opus 5.5) with Antti Luode.*
