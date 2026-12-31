# Stricter split, seven more seeds, 31 December 2026

Seeds 0, 1, 2, 6, 7, 8 and 9 with every GCD divisible by 11, 13 or 19 withheld. NVIDIA A10 cards, code of commit ebde203. Rules, thresholds and
predictions were written in `PROTOCOL.md`, and the reading in `scripts/strict_reading.py`, before the run. Its output is
`strict_more_reading.txt`. Three runs were interrupted and continued from their last checkpoint.

| Seed | Test accuracy, 16 loops | 11 | 13 | 19 | **Mean** | "dropped" | Lost after the peak | answer 3: a - b of 6, 12, 24 / 3, 96, 192 |
|---|---|---|---|---|---|---|---|---|
| 1 | 98.5% | 65.5% | 76.0% | 86.9% | **76.1%** | 8% | 9.0 points | 74% / 0% |
| 6 | 98.4% | 65.1% | 89.4% | 77.9% | **77.5%** | 8% | 3.9 points | 64% / 0% |
| 9 | 98.7% | 74.3% | 87.3% | 89.9% | **83.8%** | 2% | 5.9 points | 56% / 0% |
| 0 | 78.5%, not learned | 3.5% | 6.9% | 9.3% | 6.6% | 37% | | |
| 2 | 76.2%, not learned | 0.8% | 1.9% | 2.8% | 1.9% | 46% | | |
| 7 | 77.0%, not learned | 1.4% | 2.7% | 4.3% | 2.8% | 45% | | |
| 8 | 76.6%, not learned | 1.0% | 1.8% | 2.1% | 1.6% | 51% | | |

11, 13 and 19: GCD exactly that number, neither number divides the other, loop budget chosen on validation.

![learning curves](strict_more_summary.png)

## Reading by the rules

| Question | Result | Prediction |
|---|---|---|
| 1. Do the missing examples hinder learning? | **yes**: 3 of 7 learned, with the usual split 10 of 10 (Fisher p = 0.015) | 3 to 5 of 7: holds |
| 2. Does the procedure carry over to primes without examples? | **yes, in part**: 3 of 3 above 50% (76 to 84%), none prime by prime | holds |
| 3. Is it lost again? | **not confirmed**: 0 of 3 lose 10 points | **fails** |
| 4. Is it the same procedure as in the main series? | same mistake in 3 of 3 | holds |

## What can be said

- **A network that learns the task also handles primes it never had an example of.** This holds for all three new networks, and for seed 4 before
  them (68%). Checking primes one by one would give close to 0% there.
- **Learning is less reliable with this split.** The networks that do not learn stay at 76 to 79%, below the {2, 3} list (92.9%).
- **It is one or the other.** No network learned the ordinary task without the withheld primes, and none got the primes without the task.

## What cannot be said

- **Why the split hinders learning.** It removes 11% of the training examples, and with them three primes. Fewer rare GCDs, fewer
  different primes, or a changed mix of examples could each be the reason.
- **That the four networks would never learn.** They had not after 50,000 steps.
- **That the procedure is complete.** 76 to 84% is not 100%, and the threshold of 50% was chosen after seeing seed 4.
- **Which procedure it is.** The detector names none.

## Descriptive, not part of the rules

- All three lose 4 to 9 points on withheld GCDs after their peak, while the ten networks with the usual split lose at most 2.3. The effect may exist, but
  it is smaller than the 10 points that were asked for, so it counts as not confirmed.
- From the kept models, mean over 11, 13 and 19 at 16 loops (`strict_more_curves.json`): best 93%, 95% and 93% between steps 34,000 and 40,000, at the
  end 82%, 91% and 87%. The best values are picked after the fact and therefore a little too high.
- The loop budget chosen on validation (48, 32, 32) lowers these primes further, to the 76 to 84% of the table. Validation contains
  none of them, so it cannot see the damage.
- Both stages together: 4 of 10 seeds learned, against 10 of 10 with the usual split.
