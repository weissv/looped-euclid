# Small networks without weight sharing, 1 January 2027

**Correction, later the same day:** looped networks of the same width do not learn the task either, see `NARROW.md`. So this stage says nothing about sharing, and the second
point under "What can be said" is withdrawn. Apart from the pointer to `NARROW.md`, the text below is unchanged.

Is a small size enough, or does sharing the weights matter? Looped networks have shared weights and are also 16 times smaller than "untied".
Here the network of "untied" is cut to the size of the looped one: 32 layers with their own weights, width 16 instead of 64. The loss is always taken
after layer 32. Seeds 0 to 4, usual split, 50,000 steps, 41 to 57 minutes per network on an Apple M5 Pro GPU, two at a time, code of commit 8489205. The rules
and the prediction were written in `PROTOCOL.md`, and the reading in `scripts/size_reading.py`, before the run. Its output is `size_reading.txt`.

| Networks | Weights | Width | Parameters | Training pairs | Test pairs | Unseen GCDs | Pass |
|---|---|---|---|---|---|---|---|
| untied | own for every layer | 64 | 1.59 million | 82.6 to 88.6% | 72.2 to 76.8% | 10.8 to 15.9% | 0 of 5 |
| **small** | **own for every layer** | **16** | **0.10 million** | **69.8 to 77.1%** | **68.7 to 74.3%** | **1.1 to 1.4%** | **0 of 5** |
| loop16 | shared | 64 | 0.10 million | 98.7 to 99.0% | 99.0 to 99.2% | 96.6 to 97.8% | 5 of 5 |

Test is from the final report, training pairs are a sample in the last line of the log, unseen GCDs are the mean of the last three evaluations. A
network passes with at least 95% on test pairs and at least 80% on unseen GCDs. The divisor list {2, 3} alone gives 92.7% on test pairs.

![learning curves](small_summary.png)

## Reading by the rules

**A small size alone is not enough. It stays possible that width 16 is too narrow for the task.** 0 of 5 pass, the prediction was 0 or 1.
The second half of the prediction holds too: the gap between training and test pairs is -0.4 to +2.8 points, against 10 to 13 in "untied".

## What can be said

- **With about the same number of parameters, five of five networks with shared weights learned the task and none of the five without.**
  Fisher p = 0.008, two-sided.
- **The looped network does not win merely because it has few parameters.**
- **These networks fail in another way than "untied".** "untied" fits its training pairs better than new ones. The small ones do not
  even fit the training pairs: the loss ends at 0.10 to 0.11, against 0.015 to 0.024 in "untied" and 0.001 in "loop16".

## What cannot be said

- **That sharing is the cause.** At equal size the width differs, 16 against 64. A network that cannot fit its training pairs says little about what
  sharing does for generalisation. As written before the run, a failure is weaker evidence than a success would have been.
- **Why they do not fit.** Too narrow, or hard to train with this recipe: 32 narrow layers, and a learning rate chosen for the looped
  network. The runs do not tell these apart.
- **That a small network without sharing cannot learn this.** The loss was still falling slowly at the end, though accuracy on new pairs hardly moved
  over the last 10,000 steps.

## What would separate them

A **looped network of width 16** (always 16 loops, about 6,700 parameters). If it learns, width 16 is enough and the failure here is not
a lack of width. If it fails as well, this stage says nothing about sharing. The other missing case, shared weights with 1.58 million parameters
("big"), asks whether sharing still works in a large network. The first was run as the stage "narrow", see `NARROW.md`.

## Descriptive, not part of the rules

- **The mistake of `MISTAKE.md`:** if the GCD is 1 and the numbers differ by 6, 12 or 24, four of the five answer 3 in 26 to 48% of cases, and in 29 to 48%
  if they differ by 3, 96 or 192. In seed 0 it is 4 and 7%. None shows the pattern of the networks that learned (`mistake_small.json`).
