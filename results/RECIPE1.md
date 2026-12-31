# Recipe change 1: numbers up to 1023, 31 December 2026

Three seeds, answers only, otherwise the same recipe as in `FEASIBILITY.md`. 826,837 training pairs.
About 46 minutes per network on an Apple M5 Pro GPU.

| Seed | Test accuracy | Averaged over GCD 1..30 | Unseen GCD | Detector |
|---|---|---|---|---|
| 0 | 98.4% | 99.2% | 96.0% | undetermined |
| 1 | 99.2% | 99.6% | 96.6% | undetermined |
| 2 | 98.9% | 99.7% | 94.4% | undetermined |
| *divisor list {2, 3}* | *92.7%* | *46.2%* | *0%* | |
| *divisor list {2, 3, 5, 7}* | *98.2%* | *80.8%* | *11%* (21 = 3 x 7) | |

![learning curves](recipe1_summary.png)

## Decision

All three seeds beat the {2, 3} list on both scores. **The recipe passes, and the main series uses
numbers up to 1023.**

## What can be said

- **Not a divisor list, and not memorisation.** GCDs 11, 13, 19 and 21 never occurred in training,
  yet 94 to 97% of such pairs are answered correctly. A list of known divisors cannot do that.
- **Learning was sudden.** All three seeds stay below 35% for about 12,000 steps, then rise to over 90%
  within roughly 6,000 steps.
- **The three seeds learned the same thing.** Within a GCD class, the loop at which a pair is solved
  correlates 0.83 to 0.84 between seeds. Their errors overlap: 42 shared wrong answers between seeds 0
  and 1, where about 1 would be expected if they erred independently. Typical error: GCD 1, answer 3, 5 or 7.
- **None of the listed algorithms.** Solve time is barely related to the steps of remainder Euclid,
  subtraction or Stein (rank correlation -0.21 to 0.19). It follows the size of the larger number
  more closely (0.43). The digit swap names no algorithm either.
- **No general procedure yet.** On numbers above 1023 all three fall below the {2, 3, 5, 7} list
  (71 to 83% against 86%), and more loops make it worse, not better.

So the networks found a general way to compute the GCD within the training range, the same way for
every seed, and it is not one of the three algorithms we can test for. This is "undetermined" under
the protocol, not a negative result.

## What cannot be said yet

- **That the loop is responsible.** The same network without weight sharing has not been trained on this
  range. That is the next stage.
- **That the shared order comes from the procedure.** The seeds also share the training distribution, which
  could make the same pairs hard.

`scripts/shared_order.py` repeats the comparison between seeds on other test pairs (0.81 to 0.89) and adds
Brent-Kung plus-minus and Bernstein-Yang divstep. They do not explain the order either (0.36 at most).

## Correction, 31 December 2026

"Not a divisor list" holds for a list of known GCDs only. Multiples of the withheld GCDs (22, 33, 26, ...) stayed in
training, so a network that checks every prime separately could reach the same score. The stage "strict" in
`PROTOCOL.md` tests this. Accuracy by withheld GCD at 16 loops, without pairs where one number divides the other:

| Seed | 11 | 13 | 19 | 21 |
|---|---|---|---|---|
| 0 | 92.5% | 94.7% | 96.7% | 97.3% |
| 1 | 92.7% | 95.3% | 96.9% | 97.1% |
| 2 | 91.0% | 94.9% | 96.6% | 96.9% |

For 11, 13 and 19 the most common wrong answer is 1.

**Larger numbers.** "On numbers above 1023 all three fall below the list" was partly an artefact: the range 1024..2047 was tested
with a spare leading zero. With the right width they reach 94%, against 86% for the {2, 3, 5, 7} list. On 2048..4095 the
statement holds (71 to 75%), but a network known to run Stein's algorithm fails there in the same way.
