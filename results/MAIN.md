# Main series: seven looped networks, 31 December 2026

Seeds 3 to 9, answers only, numbers up to 1023, 50,000 steps. The recipe of `RECIPE1.md`, unchanged.
46 to 54 minutes per network on an Apple M5 Pro GPU. All seven runs are listed.

| Seed | Test accuracy | Averaged over GCD 1..30 | Unseen GCD, 16 loops | Unseen GCD, chosen loops | 1024..2047 | Detector |
|---|---|---|---|---|---|---|
| 3 | 98.8% | 99.7% | 95.8% | 96.5% (24) | 94.8% | undetermined |
| 4 | 99.3% | 99.8% | 93.3% | 94.4% (48) | 91.0% | undetermined |
| 5 | 96.8% | 99.2% | **89.2%** | **85.4%** (24) | **84.5%** | undetermined |
| 6 | 98.7% | 99.4% | 96.1% | 96.0% (24) | 91.0% | undetermined |
| 7 | 98.8% | 99.7% | 95.3% | 96.5% (24) | 94.0% | undetermined |
| 8 | 98.8% | 99.0% | 95.2% | 97.9% (32) | 94.0% | undetermined |
| 9 | 98.8% | 99.7% | 95.3% | 97.5% (32) | 93.1% | undetermined |
| *divisor list {2, 3}* | *92.7%* | *46.2%* | *0%* | | | |
| *divisor list {2, 3, 5, 7}* | *98.2%* | *80.8%* | *11%* (21 = 3 x 7) | | *85.6%* | |

Test accuracy, the average and 1024..2047 are at 16 loops. "Chosen loops" is the budget that was best on validation; the detector
uses it. Seed 5 learned late: it passed 50% on unseen GCDs near step 29,000, the others between 12,000 and 22,000.

![learning curves](main_summary.png)

## Predictions written before the run

| Prediction | Result |
|---|---|
| all seven beat the {2, 3} list on both scores | holds, 7 of 7 |
| all seven reach at least 90% on unseen GCDs | **fails: 6 of 7**, seed 5 has 85.4% (89.2% at 16 loops) |
| the detector stays undetermined | holds, 7 of 7 |
| solve times of any two seeds correlate at least 0.7 inside a GCD class | holds: 0.71 to 0.90 over 21 pairs of seeds and 5 classes |

## Predictions about the procedure, found on seeds 0 to 2 and written before these networks were probed

| Seed | answer 3 if GCD is 1 and a - b is 6, 12 or 24 | same, a - b is 3, 96 or 192 | answers for its own pair after the input is replaced at loop 2 |
|---|---|---|---|
| 3 | 68% | 0% | 96.5% |
| 4 | 61% | 0% | 99.0% |
| 5 | 73% | 0.8% | **88.6%** |
| 6 | 67% | 0% | 90.3% |
| 7 | 73% | 0% | 97.5% |
| 8 | 57% | 0% | 97.3% |
| 9 | 61% | 0% | 98.4% |

1. **The error pattern: confirmed in 7 of 7** (needed: at least 25% and at most 5%, in six of seven). 117 and 128 test pairs per
   network, the same pairs for all. The overall error rate for GCD 1 is 1.3 to 3.9%.
2. **Work from the state: confirmed in 6 of 7** (needed: at least 90% in six of seven).
3. **Numbers 1024 to 2047: confirmed in 6 of 7** (needed: at least 90% in six of seven). On 2048..4095 all fall to 50 to 73%.

## What can be said

- **The result repeats.** Fresh networks learn a procedure that works on GCDs withheld from training, but one of seven is
  clearly weaker.
- **They fail in the same specific way.** A small multiple of 3 as the difference of two numbers misleads all of them; an
  equally valid large one does not. The same holds for 5 and 7, more weakly.
- **None of the known algorithms fits** the solve times or the digit swap.

## What cannot be said

- **That the shared mistake is a trace of the procedure.** A later check found a simpler reason in the training data, see `MISTAKE.md`.
- **What the procedure is.** "Form differences, remove factors of two, accept a small odd result too early" agrees with the error
  pattern, but other procedures may agree with it as well. It needs a test that could refute it.
- **That unseen GCDs are solved without checking primes.** Multiples of 11, 13 and 19 were in training. The stage "strict" tests this.
- **That sharing weights is the cause.** The controls came later, see `LOOP16.md` and `NARROW.md`.

Data: `main/`, `main_summary.csv`, `probes_main.json`, `shared_order_main.json`. The reports were recomputed after the series with the
corrected width for larger numbers; every other value is identical to the original report.
