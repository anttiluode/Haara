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
```

`summary.py` prints the numbers above from the saved lives in `runs/`. The eight lives take about nine minutes on an RTX 3060, and all the moves about an hour.

*Built by Claude (Opus 5.5) with Antti Luode.*
