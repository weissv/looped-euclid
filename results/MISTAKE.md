# Where the shared mistake comes from, 31 December 2026

All networks that learned answer 3 when the GCD is 1 and a - b is 6, 12 or 24, but not when it is 3, 96 or 192. That looked like a trace of
their procedure. This check asks whether networks that did **not** learn make the same mistake. Finished networks only, no training. The rule and the
prediction were written into `PROTOCOL.md` before the measurement, but both were committed together with the result.

Answer 3 for test pairs with GCD 1, at 16 loops:

| Networks | a - b is 6, 12, 24 | a - b is 3, 96, 192 | other multiples of 3 |
|---|---|---|---|
| untied, 5 networks, not learned | 32 to 65% | 41 to 62% | 7 to 9% |
| stricter split, 6 networks, not learned | 54 to 91% | 12 to 89% | 1 to 6% |
| stricter split, 4 networks, learned | 56 to 74% | 0 to 0% | 0 to 1% |
| usual split, 4 of the looped networks, learned | 55 to 73% | 0 to 1% | 0 to 2% |

## Reading

- **By the rule:** 0 of 5 "untied" networks show the full pattern, as predicted. So the pattern belongs to the networks that learned.
- **The rule was too coarse.** It asks for both halves at once. The first half, answering 3 for 6, 12 and 24, is there in every network, 32 to 65% in
  "untied". Only the second half is special to the networks that learned: they no longer make the mistake for 3, 96 and 192.

## A simple explanation, found after the measurement

The training data favour this mistake. Among training examples with a - b = 3 x 2^j and at least one odd number, the GCD is 3 in about 60% of cases and 1
in about 40%, for every j from 0 to 7 (`scripts/mistake.py --data`). A network that only looks at the difference does best by answering 3. For 5 x 2^j
the share of 5 is 54 to 58%, for 7 x 2^j the share of 7 is 51 to 56%, which fits the weaker mistakes seen there.

## What follows

- **The mistake is much weaker evidence about the procedure than we thought.** That it is shared can come from the shared training data. "Form
  differences, remove factors of two, accept a small odd result too early" is no longer needed to explain it.
- **It suggests that the networks use the difference of the two numbers**, also the ones that do not generalise.
- **What is left to explain** is why the networks that learned correct it for 3, 96 and 192 but not for 6, 12 and 24.
- A direct test: train on data in which these differences do not favour 3. If the mistake disappears, it came from the data.
