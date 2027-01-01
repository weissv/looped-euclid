# Looped networks of width 16, 1 January 2027

The small networks without sharing (`SMALL.md`) did not even fit their training pairs. Is width 16 enough at all? Here the same network has shared weights: width 16,
always 16 loops, 6,682 parameters. Width, depth, loss, split and number of steps are those of "small". Seeds 0 to 4, 30 to 48 minutes per network on an Apple M5 Pro
GPU, two at a time, code of commit a9e5d4f. The rules and the prediction were written in `PROTOCOL.md`, and the reading in `scripts/narrow_reading.py`, before the run.
Its output is `narrow_reading.txt`.

| Networks | Weights | Width | Parameters | Training pairs | Test pairs | Unseen GCDs | Pass |
|---|---|---|---|---|---|---|---|
| untied | own for every layer | 64 | 1.59 million | 82.6 to 88.6% | 72.2 to 76.8% | 10.8 to 15.9% | 0 of 5 |
| loop16 | shared | 64 | 0.10 million | 98.7 to 99.0% | 99.0 to 99.2% | 96.6 to 97.8% | 5 of 5 |
| small | own for every layer | 16 | 0.10 million | 69.8 to 77.1% | 68.7 to 74.3% | 1.1 to 1.4% | 0 of 5 |
| **narrow** | **shared** | **16** | **0.007 million** | **66.5 to 72.1%** | **65.4 to 71.8%** | **0.3 to 2.4%** | **0 of 5** |

Measured as in `SMALL.md`. The divisor list {2, 3} alone gives 92.7% on test pairs.

![learning curves](narrow_summary.png)

## Reading by the rules

**Width 16 is too narrow for this recipe, and "small" says nothing about sharing.** 0 of 5 pass, the prediction was at most 1, so it holds.

**The second prediction failed.** It said that sharing would at least help on unseen GCDs at width 16, by 10 points or more. There is no such sign: 0.3 to 2.4% against 1.1 to
1.4%. The loss ends higher than in "small", at 0.13 to 0.17 against 0.10 to 0.11.

## What can be said

- **At width 16 nothing is learned, with or without sharing.** The advantage of shared weights is seen at width 64 only: 5 of 5 against 0 of 5.
- **The question of size is open again.** `SMALL.md` concluded that the looped network does not win merely because it has few parameters. That conclusion is withdrawn:
  the small networks could not have shown it.

## What cannot be said

- **That width is the reason.** The rule says "too narrow", but "narrow" also has 16 times fewer parameters than "small". Its failure may come from that as well. Either way
  it does not show that width 16 is enough, and that was the question.
- **That sharing never helps in narrow networks.** Only one recipe was tried, with a learning rate chosen for width 64.

## What is left

"untied" and "loop16" have the same width, depth and loss and differ only in sharing. That comparison stands. Open is how sharing helps: through fewer parameters, or through
using the same step again. The remaining case of the table is "big": shared weights with 1.58 million parameters, width 256. If it learns, a large number of parameters is not
what stops "untied". It is prepared, see `PROTOCOL.md`.

## Descriptive, not part of the rules

- **The mistake of `MISTAKE.md`** is weak here: answer 3 in 1 to 15% of cases if the numbers differ by 6, 12 or 24, and in 5 to 20% if they differ by 3, 96 or 192
  (`mistake_narrow.json`).
