# Control for the loop: always 16 loops, 31 December 2026

Looped networks as in the main series, but the loss is always taken after loop 16, as in "untied", instead of after a random loop
from 4 to 16. Seeds 0 to 4, usual split, 50,000 steps, about 75 minutes per network on NVIDIA A10 cards, code of commit b4f37e4. The rules and the
prediction were written in `PROTOCOL.md`, and the reading in `scripts/loop_reading.py`, before the run. Its output is `loop16_reading.txt`.

| Networks | Weights | Parameters | Loss after | Test pairs | Unseen GCDs | Pass |
|---|---|---|---|---|---|---|
| untied | own for every layer | 1.59 million | loop 16 | 72.2 to 76.8% | 10.8 to 15.9% | 0 of 5 |
| **loop16** | **shared** | **0.10 million** | **loop 16** | **99.0 to 99.2%** | **96.6 to 97.8%** | **5 of 5** |
| recipe1 and main | shared | 0.10 million | random, 4 to 16 | 96.8 to 99.3% | 88.6 to 95.8% | 10 of 10 |

All at 16 loops. Test is from the final report, unseen GCDs are the mean of the last three evaluations in the log. A network passes with at least
95% on test pairs and at least 80% on unseen GCDs.

![learning curves](loop16_summary.png)

## Reading by the rules

**The random number of loops is not needed.** 5 of 5 pass, the prediction was at least 4 of 5, so it holds.
Against "untied" the difference is 5 of 5 to 0 of 5 (Fisher p = 0.008, two-sided).

## What can be said

- **The advantage over "untied" does not come from the random number of loops.** With the same loss, the networks with shared weights
  generalise and the ones without do not.
- **What is left is sharing the weights, together with the smaller size it brings.**

## What cannot be said

- **That the loop itself is the cause.** Sharing also makes the network 16 times smaller, and a smaller network memorises less. A
  network without sharing but with about 0.10 million parameters would be needed to separate the two.
- **That a network without sharing cannot learn this.** The recipe was chosen on looped networks.
- **Which procedure it is.** The detector names none for any of the five.

## Descriptive, not part of the rules

- **The answer comes later.** After 8 loops these networks are right on 56 to 65% of test pairs, the ones trained with random loops on 90 to 96%.
- **The same odd mistake.** If the GCD is 1 and the numbers differ by 6, 12 or 24, the answer is 3 in 60 to 71% of cases, and never if they differ
  by 3, 96 or 192 (`probes_loop16.json`). In the main series it was 57 to 73%. So the mistake does not come from the random number of loops either.
- **Unseen GCDs are slightly better** than with random loops. The ranges do not overlap, but this was not predicted, and most of the
  other networks were trained on different hardware.
- **Larger numbers:** 97.0 to 97.4% on 1024 to 2047 (random loops: 84 to 95%), 85 to 89% on 2048 to 4095 (50 to 75%). On the second range
  the divisor list {2, 3, 5, 7} alone gives 86%, so this is not evidence of a general procedure.
- **Too many loops can hurt:** with 64 loops seed 4 falls to 36% on 1024 to 2047, the others stay at 81 to 97%.
- In 4 of 5 networks the digit swap test finds the original numbers in the state. In the ten networks with random loops it found nothing.

Later: the small network without sharing has been run, see `SMALL.md`. It cannot answer the question, see `NARROW.md`.
