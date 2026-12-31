# Stricter split, 31 December 2026

Every GCD divisible by 11, 13 or 19 is withheld, not only 11, 13 and 19 themselves. That removes 0.6% of the training pairs, but
11% of the training examples, because rare GCDs are drawn more often. Everything else is as in the main series. Trained on NVIDIA A10 cards,
code of commit c129900. The measure, thresholds and predictions were written in `PROTOCOL.md` before the run.

## Does other hardware change the result?

Seed 3 of the main series, trained there again: 98.2% on test pairs (first time 98.8%), 93.5% on unseen GCDs (96.5%). Both are
inside the range of seeds 0 to 9, so the comparison with the main series is allowed. The run was interrupted once and
continued from step 29,000; step 30,000 is therefore in its log twice.

## Results

Accuracy on GCD exactly 11, 13 and 19, without pairs where one number divides the other, at the loop budget chosen on validation.

| Network | Test accuracy, 16 loops | 11 | 13 | 19 | **Mean** | Larger multiples | "dropped" | Same seed, main series |
|---|---|---|---|---|---|---|---|---|
| answers only, seed 3 | 85.9%, **not learned** | 11.1% | 17.3% | 29.2% | 19.2% | 53 to 79% | 16 to 31% | 96.9% |
| answers only, seed 4 | 98.6% | 47.2% | 77.3% | 78.9% | **67.8%** | 76 to 91% | 5 to 13% | 94.7% |
| answers only, seed 5 | 77.2%, **not learned** | 1.1% | 2.1% | 2.5% | 1.9% | 21 to 29% | 49 to 51% | 86.6% |
| control: runs Stein | 98.5% (100% at 24 loops) | 100% | 100% | 100% | 100% | 100% | 0% | |
| control: shown subtraction, separate answer | 99.9% | 73.1% | 73.9% | 85.2% | 77.4% | 93 to 97% | 3 to 6% | |

![learning curves](strict_summary.png)

## Reading under the protocol

- **No row of the outcome table is reached.** Seeds 3 and 5 stay below 95% on ordinary pairs, so by the rule they are left out of the
  reading. One network is left, and the table asks for two of three. **The stage is inconclusive.**
- **The prediction fails.** At least 50% in two of three seeds was expected; it is one of three. The first prediction, that all
  three fail and mostly drop the factor, fails as well.
- **The Stein control passes**, so the split can be learned.
- **The second control reaches 77%, not 90%.** It holds the subtraction states and is right on 99.9% of ordinary pairs, yet its answer output
  misses about a quarter of these GCDs. So 90% was too high a bar for a network with a separate answer output.

## What can be said

- **Seed 4 does not check primes one by one.** It gives the right answer in 68% of cases for primes it had no example of. Checking primes separately would give
  at most 20%, and at least 80% "dropped"; here "dropped" is 5 to 13%.
- **Seed 4 makes the mistake seen in all main networks**: GCD 1 and a - b of 6, 12 or 24 gives the answer 3 in 68% of cases, 0% for 3, 96 or 192.

## Exploratory, seen only after the run

- **Seed 4 had it and partly lost it.** On withheld GCDs (all of them, multiples and 21 included) it reached 96% at step 26,000 and fell to 71%
  by step 50,000, while validation still rose from 97 to 98.5%. A possible reason: nothing in training rewards an
  answer that never occurs, so further training unlearns it. One network, no saved models from the way: a hypothesis.
- **The sudden rise came late or not at all** in two of three seeds. Seed 3 was still rising at the end. With the full split all ten networks rose
  between steps 12,000 and 29,000. Whether the missing examples or chance is the reason, three seeds cannot tell.

## What cannot be said

- That looped networks in general find a procedure that carries over to new primes. This rests on one network.
- That they do not. Two networks did not learn the ordinary task, so their failure says nothing about it.

Data: `strict/`, `repeat/`, `strict_summary.csv`, `probes_strict.json`.
