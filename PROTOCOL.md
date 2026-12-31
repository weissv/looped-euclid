# Protocol

Written on 30 December 2026, before any full-size run. Changes after that date go into the
log at the bottom, with a reason. Nothing above the log is edited silently.

## Question

Which procedure for the greatest common divisor does a weight-tied (looped) transformer
settle on when it is shown only the answers?

"Euclid" is one possible outcome, not the desired one.

## Hypotheses and what each one predicts

| | Solve time depends on | Errors | GCDs never shown in training | Gluing the states of two pairs (digit swap) |
|---|---|---|---|---|
| **H0 divisor list** (as in Charton, 2024) | the GCD only | largest known divisor | impossible | no exact prediction |
| **H1 Euclid with remainder** | remainder steps | pairs with many remainder steps | possible | GCD of the two glued remainder states |
| **H2 subtraction** | sum of quotients | skewed and nearly equal pairs | possible | GCD of the two glued subtraction states |
| **H3 Stein (binary)** | halvings and subtractions | long binary chains | possible | GCD of the two glued Stein states |
| **H4 memorisation** | nothing | unseen pairs | impossible | no exact prediction |

H1 and H2 can be told apart because, within one GCD class, their step counts are
*negatively* correlated (Spearman -0.62 for GCD 1 and numbers below 256): what is easy for
one is hard for the other. Example: (267, 264) takes 2 remainder steps and 89 subtractions.

Expectations, stated in advance so that they can be wrong:
1. Without loops the network ends at H0.
2. With loops and answers only, H0 is still the most likely outcome. In base 2, H3 is the
   most likely of the iterative ones: halving is a shift by one digit.
3. H2 cannot be complete at 16 loops, since some pairs need up to 255 subtractions.

## Data

- Operands 1..255, base 2, least significant digit first, both numbers on one canvas.
- Splits by a fixed hash of the *unordered* pair: about 80% train, 10% validation, 10% test.
- Every pair whose GCD is 11, 13, 19 or 21 is removed from training: the "unseen GCD" set.
  Pairs in which one number divides the other are reported separately, because copying the
  smaller number solves them.
- Training GCDs are log-uniform, P(g) ~ 1/g. With natural pairs 61% have GCD 1.
- Validation may be used for tuning. **Test and unseen-GCD sets do not influence any choice**
  about training. (The training log prints unseen-GCD accuracy; it is not used for selection.)

## Model and training

One block of 2 layers, width 64, 4 heads, applied 4 to 16 times (drawn anew for every batch).
Loss on the final answer only, after the last loop. AdamW, batch 1024, 50,000 steps.
Exact values are in `scripts/experiments.py`.

## Evidence

The detector (`euclid/detector.py`) combines three tests; thresholds are in `RULES`.
They were set on programs with a known algorithm and are frozen.

1. **Timing.** Rank correlation between solve time and step count inside each GCD class,
   controlling for the size of both numbers. Needs rho >= 0.60 and a lead of >= 0.10 over
   the runner-up, both at the lower end of a bootstrap 95% interval.
2. **Errors.** At least 95% agreement with "largest known divisor", at least 80% on the
   wrong answers, at least 50 wrong answers, and under 20% on unseen GCDs.
3. **Digit swap.** The state is a canvas with one vector per digit. Cut it between two digits
   and glue the low part of pair A to the high part of pair B. If the state holds the numbers
   (x, y) of algorithm X, the glued state holds two known numbers, and the network must answer
   with *their* GCD. At least 50% of outputs must equal this prediction, at least 30 points
   above shuffled predictions, and at least 15 points above every rival. Rivals include close
   relatives of Euclid and the null hypothesis that the state merely stores the input.

| Timing | Digit swap | Verdict |
|---|---|---|
| X | X | the network **runs X** |
| no match | X | "X steps, early answer": it goes through X's numbers but answers before X ends |
| X | no match | "X (timing only)": not a claim |
| no match | no match | undetermined, which is also a result |

Naming an algorithm requires accuracy of at least 90%. Accuracy alone is never evidence:
checking 2, 3, 5 and 7 already gives about 97%.

Limits known in advance:
- The digit swap assumes that the network keeps numbers digit by digit, position by position. A
  network trained on answers may store them differently. Then the test finds nothing, and
  that is **not** evidence that no algorithm is there.
- An algorithm outside the library may be reported as its nearest relative, "timing only".
- With 15% wrong answers the detector usually declines, with very noisy states always. In 81
  stress checks it never named a wrong algorithm.

## Series

| Stage | Runs | Purpose |
|---|---|---|
| feasibility | 3 | does answer-only training work at all; one network of each other kind |
| recipe1 | 3 seeds | recipe change 1, see the log |
| controls | 9 | shown the steps, and the answer *is* the last step: the detector must name them |
| separate | 6 | shown the steps, but with a separate answer: does the answer wait for them? |
| main | seeds 3 to 9 | the question; seeds 0 to 2 are the stage recipe1 |
| untied | 5 seeds | same depth, no weight sharing |
| base | 2 x 5 | bases 3 and 10 |
| budget | 3 x 3 | at most 4, 8 or 32 loops |

Results are given per run, never only as an average: different seeds may learn different
procedures. All runs are reported, including failed ones.

**Loops at test time.** 1x, 1.5x, 2x or 3x the training maximum, whichever is best on validation.

**Larger numbers.** Networks trained below 256 are run on numbers up to 1023 with 1x, 2x and
4x the training loops. Extra loops helping on exactly the pairs with more steps supports an
algorithm; no gain from extra loops counts against one.

## Stopping rules

- If the feasibility run does not beat the {2, 3} divisor list on both the ordinary and the balanced score, the
  main series does not start. The training recipe is changed, on validation data only.
- At most 5 recipe changes. After that the negative result is written up.
- If the detector fails to name at least 7 of 9 controls that reached 90% accuracy, no claim is made about the main
  series until the detector is fixed and recalibrated on fresh controls.

## Log

### 30 December 2026, before any full-size run

- **Intervention test replaced.** The first version located a number in the state with a linear
  probe and overwrote it. It passed on all programs but failed on a real network that has to run
  Stein's algorithm: 1% hits. The digit swap needs no probe and gives 71% there (chance 14%).
  Lesson: programs alone do not validate a detector. Three trained networks are now part of the
  test suite.
- **Controls changed.** A network shown the steps but given a separate answer output does not wait
  for the algorithm to end, so it is not a clean control. Controls now read the answer from the
  step itself (`answer_from_trace=1`). The original setting became the stage "separate".
- **Expectation added.** One loop (two layers) can hold one subtraction (100%) or one Stein step
  (99.6%), but not one division with remainder (83%; 86% with four layers), after 4,000 training
  steps on numbers below 128. So remainder Euclid with one step per loop is the least likely of
  the three.
- **Test-time loops** are chosen on validation, because a network may spoil a finished answer.

### 31 December 2026, after the feasibility stage

- **Feasibility failed for answers only**: 83.7% against 92.6% for the {2, 3} list on ordinary pairs,
  56.7% against 48.0% averaged over GCDs. Both controls work. See `results/FEASIBILITY.md`.
- **Recipe change 1 of 5: numbers up to 1023 instead of 255.** Reason: the network reached 100% on the
  51,599 training pairs and 84% on new ones, so it memorised. Nothing else changes.
- **Fixed before the run:** three seeds, and the recipe passes if at least two of them beat the {2, 3}
  list on both scores (92.4% and 46.2% on all test pairs of this range). All three are reported. If it
  passes, the main series uses this range.

### 31 December 2026, after recipe change 1

- **Recipe 1 passes**: three of three seeds beat the {2, 3} list on both scores. See `results/RECIPE1.md`.
  From now on every stage uses numbers up to 1023; feasibility keeps 255, as it was run.
- **Observation, not a claim:** all three seeds learn the same procedure, which the detector does not
  recognise. Added before the main series: solve-time agreement between seeds and shared errors are
  reported for every stage, because they show whether different seeds converge.
- **Seeds 0 to 2 chose the recipe**, so they are reported apart from the fresh seeds 3 to 9 of the main series.
- **"untied" moves ahead of "main".** Without it nothing can be said about the loop: the new range may be
  enough for an ordinary network too. Prediction, written before the run: at the same depth the network
  without sharing is clearly worse on unseen GCDs. If it does as well, the loop is not the reason and the
  title of the work has to change.
- **Search for the unknown procedure is exploratory.** A candidate found on seeds 0 to 2 has to be tested on
  seeds 3 to 9.

### 31 December 2026, after the untied stage

- **The prediction holds**: without weight sharing all five seeds stay at 10 to 15% on unseen GCDs, against
  94 to 97% for the looped network. See `results/UNTIED.md`. The title stays.
- **This does not yet show that sharing is the cause.** The network without sharing has 16 times the
  parameters, and its loss is always taken after loop 16 instead of a random loop from 4 to 16.
- **Next is the main series, seeds 3 to 9, unchanged.** No recipe change: 1 of 5 used.
- **Prediction for the main series, written before the run:** all seven seeds beat the {2, 3} list on both
  scores and reach at least 90% on unseen GCDs; the detector stays undetermined; solve times of any two
  seeds correlate at least 0.7 inside a GCD class.
