# Pilot, 30 December 2026

Five small networks trained on a two-core CPU. **One seed each, small numbers, short training.**
These runs check the instruments. They do not answer the question.

All networks are looped, 50 to 100 thousand parameters, base 2. Test pairs were never trained on. "Unseen GCD"
means pairs whose GCD (11, 13, 19 or 21) never occurred in training and where neither number
divides the other: 124 pairs below 128, 658 below 256.

| Network | Numbers | Steps | Test accuracy | Unseen GCD | Detector |
|---|---|---|---|---|---|
| answers only, 1 layer | 1..127 | 8,000 | 67.5% | 1.6% | not learned |
| answers only | 1..127 | 6,000 | 72.8% | 5.6% | not learned |
| answers only | 1..255 | 6,000 | 73.2% | 5.2% | not learned |
| shown subtraction, separate answer | 1..127 | 6,000 | 99.5% | 92.7% | subtractive steps, early answer |
| shown Stein, answer = last step | 1..127 | 5,000 | 99.5% | 92.7% | **stein** |

Accuracy is at the largest number of training loops, except Stein: 15 loops, chosen on
validation, since it needs up to 12 steps and was trained with at most 10 loops.
For comparison, checking divisibility by 2 and 3 only gives 92 to 93%.

![learning curves](pilot_summary.png)

## What we saw

**1. The detector works on a real network.** For the Stein control, solve time follows Stein's step
count (rho 0.95, against 0.09 and -0.05 for the other two). The digit swap gives the predicted
answer in 71% of cases (chance 14%), and the best match is step 1 after loop 1, step 2 after
loop 2, and so on up to loop 4.

**2. Showing the steps changed what the network learned.** Rows 2 and 4 have the same architecture,
data and training length, and differ only in the extra supervision. Without it: 73% and almost no
unseen GCDs. With it: 99.5% and 93%.

**3. The network shown subtraction does not wait for subtraction to end.** 83% of the test pairs need
more subtractions than its 8 loops. Among those with GCD above 1 it is still right in 99.4%
(358 pairs). It does use the subtraction states: the digit swap gives the predicted answer in
90% of cases. It is right earlier when the current numbers are small: after 3 loops, 95% when
the larger one is 8 to 15, and 64% when it is 64 to 127.
A possible reading is "shrink the numbers by subtraction until the GCD can be recognised". This is
a **hypothesis** from one network.

**4. Nothing works on larger numbers yet.** On numbers up to twice as large as in training, no
network exceeds 62%, with any number of loops, while a {2, 3, 5, 7} list gives 87% on the same pairs. Even
the Stein control fails. So "runs the algorithm" here means on the training range, not in general.

**5. Answers only: no success yet, and no conclusion.** 6,000 steps on a CPU is too little to say
that it cannot be learned. That is what the GPU feasibility run is for.

## Files

`pilot/<network>/`: settings, training log, weights, report. `calibration.txt`, `robustness.txt`:
the detector on known programs (180 of 180 right over ten seeds). `one_step.jsonl`: how much depth
one step needs. To recompute: `python scripts/report.py results/pilot/<network> --wide 512`.
