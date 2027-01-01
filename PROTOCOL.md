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
| loop16 | 5 seeds | weight sharing, but always 16 loops, as in untied |
| small | 5 seeds | no weight sharing, but as few parameters as the looped network |
| narrow | 5 seeds | as small, but with shared weights: is width 16 enough at all? |
| big | 5 seeds | weight sharing with as many parameters as untied |
| strict | 3 seeds + 2 controls | multiples of 11, 13 and 19 withheld too, see the log |
| strict_more | 7 seeds | the same split, seeds 0 to 2 and 6 to 9 |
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

### 31 December 2026, while the main series is running

Written after seeing the training log of seed 3 up to step 27,000, and no finished network of the main series.

- **Weakness found in the unseen-GCD test.** Only pairs whose GCD is exactly 11, 13, 19 or 21 were withheld.
  Pairs with GCD 22, 33, 26 and so on stayed in training: 5.1% of the examples have a GCD divisible by 11,
  4.1% by 13, 2.6% by 19. In base 2, 22 is 11 shifted by one digit. So a network that checks every prime
  on its own could learn to check 11 and pass. The test excludes a list of known GCDs and memorised
  pairs. It does **not** exclude prime-by-prime checking. The pointer came from an outside review.
- **Results so far are not withdrawn**, but "no divisor list can do this" was too strong. The wording is
  corrected in both README files, and `results/RECIPE1.md` has a dated correction.
- **New stage "strict"**: every GCD divisible by 11, 13 or 19 is withheld, so no training pair has both numbers
  divisible by one of them. One number alone still may be. GCD 21 stays withheld as before. Nothing else
  changes. Seeds 3, 4 and 5, to be compared with the same seeds of the main series. This is not a recipe change.
- **Control:** a network that has to run Stein's algorithm, trained on the same split. The withheld pairs
  need at most 12 Stein steps, and 16 loops are available.
- **Measure:** for each prime p, pairs with GCD exactly p where neither number divides the other. Reported next to
  it: accuracy on the larger multiples of p, and "dropped", the share of answers equal to the GCD without its
  factors p, which is what prime-by-prime checking gives for a prime it never learned.

| Outcome, mean over 11, 13 and 19 | Reading |
|---|---|
| accuracy at least 90% in two of three seeds | the procedure is not limited to primes it was trained to check |
| accuracy at most 20% and dropped at least 80% in two of three seeds | evidence for prime-by-prime checking |
| anything else | partial, reported as it is |
| control below 90% | the test is not passable on this split, no conclusion from the other networks |

  A seed below 95% on ordinary test pairs counts as not learned and is left out of this reading, but reported.
- **Prediction, written before the run:** the control passes, the three answer-only networks fail, and most of their
  wrong answers are "dropped". That would explain why no known algorithm fits their solve times.
- **What a failure would not show:** that the network computes in no general way at all. It would show that what it
  learned does not extend to a prime it had no examples for.
- **Order:** main finishes unchanged, then "strict", then the control for the loop.

### 31 December 2026, second outside review, main series still running

Written with one finished network of the main series (seed 3). Its standard report has been seen: 98.8% on test pairs,
96.5% on unseen GCDs, undetermined. The probes below have **not** been run on it, only on seeds 0 to 2.
Numbers: `results/probes_recipe1.json`, from `scripts/probes.py`.

**Defects found and corrected**

- **Larger numbers were tested on a canvas one digit too wide** in the lower range. Two spare leading zeros alone cost the
  networks 9 to 13 points on numbers they were trained on. With the right width, seeds 0 to 2 reach 94% on
  1024..2047, against 86% for the {2, 3, 5, 7} list. The earlier 77 to 83% was an artefact. On 2048..4095, where the canvas really
  has to grow by two digits, they stay at 71 to 75%. The Stein control behaves the same way: 97% and 68%. So this test
  measures tolerance to a wider canvas as much as the procedure, and a failure there is not evidence against an algorithm.
- **"dropped" in the stage "strict" was ambiguous** for GCD exactly p, where it equals the answer 1, the default of an unsure
  network. It is now counted on larger multiples only (3 for 33, 5 for 55). Pairs where one number divides the
  other are reported apart, to see whether a network merely avoids the answer 11.
- Reports of finished networks will be recomputed after the main series. Its running code is not touched.

**What the probes say about seeds 0 to 2** (exploratory)

- **They work from their state, not from the input.** If the input is replaced by another pair after loop 1, they
  still answer for the first pair in 94 to 98% of cases, and for the second in at most 2%. The state may of course
  hold a copy of the input. This also means that adding the input at every loop does not explain why the digit swap finds nothing.
- **The shared order is not a matter of size.** Solve times of two seeds correlate 0.86 to 0.88 for GCD 1, and still 0.82 to
  0.85 after removing size, bit length and powers of two.
- **Shared errors have a pattern.** If the GCD is 1 and a - b is 6, 12 or 24, the answer is 3 in 49 to 83% of cases; if a - b is 3,
  96 or 192, in at most 1.5%. The overall error rate for GCD 1 is 1 to 2%. The same is seen for 5 and 7, more weakly.
  A possible reading: the networks form differences, remove factors of two, and accept a small odd result too early.
  This is a **hypothesis**. Checking residues alone would not depend on the size of a - b.

**Predictions for seeds 3 to 9, written before the probes are run on them**

1. For GCD 1 and a - b in {6, 12, 24} together, the answer is 3 in at least 25% of the test pairs; for a - b in {3, 96, 192} together, in at
   most 5%. Confirmed if both hold in at least six of seven networks.
2. With the input replaced after loop 2, at least 90% still answer for the first pair, in at least six of seven networks.
3. On 1024..2047 with the right width, at least 90%, in at least six of seven networks.

**Stage "strict", revised before its run**

- **Second control added**: a network shown subtraction with a separate answer output. The Stein control is taught every
  step and only shows that the split is learnable. The new one asks whether an answer output that never
  produced 11, 13 or 19 can still give them. If it fails, a failure of the answer-only networks says little.
- **Passing is necessary, not sufficient.** Two steps of division followed by removing 2, 3, 5 and 7 would already give 92, 94 and
  98% on GCD 11, 13 and 19. The same shortcut is right on only 48% of ordinary pairs, so both scores are read together.
- The threshold for "dropped" (at least 80%) now applies to the larger multiples.
- **The prediction changes.** The first one, that the networks fail, stays on record above. Two results speak against it:
  all three seeds are right on every new pair with a prime GCD from 40 to 341 (466 pairs), and the errors
  point to differences. New prediction: mean accuracy over 11, 13 and 19 of at least 50% in at least two of three seeds.

### 31 December 2026, after the main series

- **All seven networks finished.** See `results/MAIN.md`. Of the four predictions made before the run three hold. **One fails:**
  seed 5 stays at 85.4% on unseen GCDs, below the 90% that was expected of all seven.
- **The three predictions about the procedure hold**: the error pattern in 7 of 7 networks, working from the state in 6 of 7, numbers
  1024 to 2047 in 6 of 7. Seed 5 is the exception in the last two. The pattern is now confirmed; its explanation is not.
- **Reports were recomputed** for seeds 0 to 9 with the corrected width. Nothing else in them changed.
- **"strict" moves to rented GPUs** (`scripts/modal_run.py`), written before the run. Settings, seeds and library versions stay the same, the
  hardware does not. To see whether that matters, seed 3 of the main series is trained there once more. If it falls
  outside the range of seeds 0 to 9 (96.8 to 99.3% on test pairs, 85.4 to 97.9% on unseen GCDs), the comparison of
  "strict" with the main series is not used, and the main seeds 3 to 5 are repeated on the same hardware.
- The predictions and thresholds for "strict" are those of the previous entry.

### 31 December 2026, after the stage "strict"

- **Hardware check passed.** Seed 3 of the main series, trained again on an A10: 98.2% and 93.5%, inside the range of seeds 0 to 9.
- **"strict" is inconclusive.** See `results/STRICT.md`. Two of three answer-only networks stay below 95% on ordinary pairs and are left out
  by the rule above. The third has 67.8% on GCD 11, 13 and 19. No row of the outcome table is reached.
- **The revised prediction fails** (one of three seeds instead of two). So does the first one.
- **The Stein control passes with 100%. The subtraction control has 77.4%**, so the 90% threshold was too high for a separate answer output.
  It is not changed after the fact; a further series would need its own threshold, written before the run.

### 31 December 2026, before the stage "strict_more"

- **What:** the split and settings of "strict", seeds 0, 1, 2, 6, 7, 8 and 9, on the same A10 cards. That makes ten seeds with each split. The number
  is fixed: no seed is added, dropped or trained longer after the results are seen.
- **Why:** "strict" left one readable network. It suggested two things: that the missing examples hinder learning, and
  that a network can find the general procedure and lose it again. Both came from looking at the results, so they need new networks.
- **Only the seven new seeds are read by the rules below.** Seeds 3 to 5 are shown next to them. The rules are in
  `scripts/strict_reading.py`, also written before the run.
- **New in the code:** the model is kept every 1,000 steps. A test checks that this does not change the training.

| Question | Measure | Reading |
|---|---|---|
| 1. Do the missing examples hinder learning? | networks with at least 95% on test pairs at 16 loops; with the usual split 10 of 10 | at most 3 of 7: yes (Fisher p < 0.02); 6 or 7: no sign of it; 4 or 5: open |
| 2. Does the procedure carry over to primes without examples? | mean over GCD 11, 13 and 19, end of training, networks that learned | at least 50% in two thirds of them: carries over; at most 20% with "dropped" at least 80% in two thirds: prime by prime; otherwise mixed |
| 3. Is it lost again? | withheld GCDs in the log: best mean of three evaluations in a row minus the last such mean, while validation falls by at most 1 point | at least 10 points in half of the networks that learned: confirmed; in none: not confirmed; otherwise mixed |
| 4. Is it the same procedure as in the main series? | GCD 1, answer 3: at least 25% for a - b of 6, 12, 24 and at most 5% for 3, 96, 192 | in two thirds of the networks that learned: confirmed |

- With fewer than three networks that learned, questions 2 to 4 are not read.
- **Why 50% and not 90%:** the control that holds the subtraction states reached 77%, so 90% cannot be asked of a separate answer output.
  Checking primes one by one would give close to 0%. The threshold is lower than before and was chosen after seeing 68% on
  seed 4, so it says "carries over in part", not "solved".
- **Why 10 points:** in the ten networks with the usual split the same measure gives 0 to 2.3 points; seed 4 of "strict" gives 23.6.
- **Predictions:** 1. between 3 and 5 of 7 learn. 2. Carries over. 3. Confirmed. 4. Confirmed. The least certain is the third: it rests on one network.
- Accuracy on 11, 13 and 19 along the way, from the kept models, is descriptive only.

### 31 December 2026, after the stage "strict_more"

- **Read by the rules written before**, see `results/STRICT_MORE.md`. 1. The missing examples hinder learning: 3 of 7 learned. 2. The procedure carries over
  to primes without examples: 3 of 3, 76 to 84%. 3. "Lost again" is **not confirmed**: 0 of 3. 4. The same mistake as in the main series: 3 of 3.
- **Three of four predictions hold, the third fails.** The networks lose 4 to 9 points, less than the 10 asked for. The threshold is not changed.
- **Next is the control for the loop.** Its settings and prediction are still to be written.

### 31 December 2026, before the stage "loop16"

- **Why:** the looped networks differ from "untied" in three things: shared weights, 16 times fewer parameters, and a loss taken after a random
  loop from 4 to 16 instead of always after loop 16. So far the difference cannot be put down to the loop.
- **What:** the looped network with the loss always after loop 16. Seeds 0 to 4, the seeds of "untied", the usual split, nothing else changed. NVIDIA A10 cards.
  The number is fixed: no seed is added, dropped or trained longer after the results are seen.
- **A network passes** with at least 95% on test pairs and at least 80% on unseen GCDs (mean of the last three evaluations in the log), both
  at 16 loops. By this rule 10 of 10 networks with random loops pass and 0 of 5 without sharing.
- **The reading** is in `scripts/loop_reading.py`, also written before the run.

| Networks that pass | Reading |
|---|---|
| 4 or 5 of 5 | the random number of loops is not needed. What is left is sharing the weights, together with the smaller size it brings (Fisher p < 0.03 against "untied") |
| 0 or 1 of 5 | sharing alone is not enough, the random number of loops is needed. The claim about the loop has to be rewritten |
| 2 or 3 of 5 | open |

- **What it cannot separate:** sharing and size. A network without sharing but with about 0.10 million parameters would be needed for that.
- **Prediction:** at least 4 of 5 pass. Confidence is moderate: a random number of loops also trains early answers, which may make learning
  easier, and "strict" showed that small changes can stop these networks from learning.

### 31 December 2026, after the stage "loop16"

- **Read by the rules written before**, see `results/LOOP16.md`. 5 of 5 pass: 99.0 to 99.2% on test pairs, 96.6 to 97.8% on unseen GCDs.
  **The random number of loops is not needed. The prediction holds.**
- **What is left** is sharing the weights, together with the smaller size it brings. This stage cannot separate the two.
- **Not decided yet:** a network without sharing and with about 0.10 million parameters. Its settings and prediction would be written before the run.

### 31 December 2026, before the check "where does the shared mistake come from"

- **Why:** all networks that learned answer 3 when the GCD is 1 and a - b is 6, 12 or 24, but not when it is 3, 96 or 192. This is the best clue to their
  procedure. It could also come from the training data or the task, and then it says nothing about a procedure.
- **What:** the same measure on finished networks that did not learn: the five of "untied", and the six of "strict" and "strict_more" below
  95% on test pairs. No training. `scripts/mistake.py`, which also gives the rate of the answer 3 for every other difference.
- **A network shows the mistake** by the rule used so far: at least 25% for 6, 12, 24 and at most 5% for 3, 96, 192.

| "untied" networks that show it | Reading |
|---|---|
| 4 or 5 of 5 | it comes from the data or the task and is no evidence about the procedure |
| 0 or 1 of 5 | it belongs to the networks that learned. That is still no proof of a procedure |
| 2 or 3 of 5 | open |

- **Prediction:** 0 or 1 of 5. Confidence is moderate. For the six networks of the stricter split there is no prediction, they are descriptive.

### 31 December 2026, after the check "where does the shared mistake come from"

- **0 of 5 "untied" networks show the full pattern, the prediction holds**, see `results/MISTAKE.md`. The rule was too coarse, though: all five answer 3 for 6, 12 and
  24 in 32 to 65% of cases, and for 3, 96 and 192 as well.
- **A simple reason, found after the measurement:** among training examples with such a difference and an odd number, the GCD is 3 in about 60% of cases. The mistake is
  therefore weak evidence about the procedure. The guess "form differences, remove factors of two, accept a small odd result too early" loses its main support.
- This check and its rule were committed together. The rule was written first, but the commit history cannot show that.

### 31 December 2026, before the stage "small"

- **Why:** sharing the weights also makes the network 16 times smaller. "loop16" and "untied" differ in both.
- **What:** the network of "untied" with width 16 instead of 64: 32 layers with their own weights, 104,722 parameters against 99,946 of the looped one. The loss is always taken
  after layer 32. Seeds 0 to 4, the usual split, 50,000 steps, nothing else changed. Trained on the Mac, like "untied". The number is fixed: no
  seed is added, dropped or trained longer after the results are seen.
- **A network passes** as in "loop16": at least 95% on test pairs and at least 80% on unseen GCDs (mean of the last three evaluations in the log).
  The reading is in `scripts/size_reading.py`, also written before the run.

| Networks that pass | Reading |
|---|---|
| 4 or 5 of 5 | a small size is enough without sharing. The claim that sharing matters falls and has to be rewritten |
| 0 or 1 of 5 | a small size alone is not enough. It stays possible that width 16 is too narrow for the task |
| 2 or 3 of 5 | open |

- **What it cannot show:** with the same number of parameters the widths differ, 16 against 64, and so does the size of each attention head, 4 against 16. A failure is
  therefore weaker evidence than a success. The learning rate was chosen for the looped network and is not tuned here.
- **Descriptive:** accuracy on training pairs minus test pairs. A gap means memorising, two low values mean that the network cannot fit the task.
- **Prediction:** 0 or 1 of 5 pass, and the gap is smaller than in "untied" (10 to 13 points). Confidence is moderate.
- **The other missing case, "big"** (shared weights, width 256, 1,578,922 parameters), takes about 7.6 hours per network on the Mac. It is not scheduled.
  Its prediction would be written before its run.

### 1 January 2027, after the stage "small"

- **0 of 5 pass, the prediction holds.** Test pairs 68.7 to 74.3%, unseen GCDs 1.1 to 1.4%. The gap between training and test pairs is -0.4 to +2.8 points, against
  10 to 13 in "untied". See `results/SMALL.md`.
- **Reading by the rules:** a small size alone is not enough, a lack of width is not excluded.
- **The second part matters.** The networks reach only 70 to 77% on their own training pairs. They do not fit the task at all, so this stage says little about what sharing
  does for generalisation.
- **A cheaper control than "big", not scheduled:** a looped network of width 16, about 6,700 parameters. If it learns, a lack of width is excluded. Its rules and prediction
  would be written before its run.

### 1 January 2027, before the stage "narrow"

- **Why:** the small networks without sharing did not even fit their training pairs. Width 16 may simply be too narrow. Then "small" says nothing about sharing.
- **What:** the network of "small" with shared weights: width 16, always 16 loops, 6,682 parameters. Width, depth, loss, split and number of steps are those of
  "small", only sharing differs. Seeds 0 to 4, trained on the Mac. The number is fixed: no seed is added, dropped or trained longer after the results are seen.
- **A network passes** as in "loop16" and "small": at least 95% on test pairs and at least 80% on unseen GCDs (mean of the last three evaluations in the log).
  The reading is in `scripts/narrow_reading.py`, also written before the run.

| Networks that pass | Reading |
|---|---|
| 4 or 5 of 5 | width 16 is enough with shared weights. A lack of width does not explain the failure of "small" |
| 1 to 3 of 5 | width 16 can be enough, the comparison with "small" stays open |
| 0 of 5 | width 16 is too narrow for this recipe. "small" says nothing about sharing |

- **Why a success would count:** a network without sharing can copy one block into all its layers, so "small" can express everything that "narrow" can. If "narrow"
  learns and "small" does not, the difference lies in training, not in what the network can express.
- **If fewer than 4 pass, a partial sign:** sharing helps at width 16 if the lowest unseen GCD accuracy in "narrow" is at least 10 points above the highest in "small"
  (1.4%). This does not replace the reading above.
- **What it cannot show:** the learning rate was chosen for the looped network, so a success holds for this recipe only. It also does not show that sharing helps in a
  large network, which is the case "big".
- **Prediction:** at most 1 of 5 passes, because 16 numbers per digit are little room for two inputs and the intermediate state. The partial sign appears. Confidence is low for
  both.
- **Seen before writing this:** a trial of 600 steps with seed 0, only to check that the code runs (41% on new pairs, close to 0% on unseen GCDs).

### 1 January 2027, after the stage "narrow"

- **0 of 5 pass, the prediction holds.** Test pairs 65.4 to 71.8%, unseen GCDs 0.3 to 2.4%. See `results/NARROW.md`.
- **The partial sign does not appear, that prediction failed.** At width 16 sharing brings no advantage on unseen GCDs.
- **Reading by the rules:** width 16 is too narrow for this recipe, and "small" says nothing about sharing. The conclusion in `results/SMALL.md` that the looped network does not win
  merely because it is small is withdrawn.
- **The rule was worded too strongly.** "narrow" also has 16 times fewer parameters than "small", so its failure does not prove that width is the reason. It only fails to show that
  width 16 is enough.
- **What stands:** "untied" against "loop16", same width, depth and loss, 0 of 5 against 5 of 5. Whether sharing helps through fewer parameters is open. The case left is "big".

### 1 January 2027, before the stage "big"

- **Why:** sharing the weights also makes the network 16 times smaller, and a smaller network memorises less. "small" and "narrow" could not separate the two, because nothing is
  learned at width 16. This stage goes the other way and makes the looped network as large as "untied".
- **What:** the network of "loop16" with width 256 instead of 64: shared weights, always 16 loops, 1,578,922 parameters against 1,590,466 of "untied". Seeds 0 to 4, the usual split,
  50,000 steps, nothing else changed. Trained on the Mac. The number is fixed: no seed is added, dropped or trained longer after the results are seen, and the result is
  read only when all five are finished.
- **A network passes** as in "loop16": at least 95% on test pairs and at least 80% on unseen GCDs (mean of the last three evaluations in the log).
- **A network that does not pass memorises** if it is right on at least 95% of its training pairs, or better on them than on test pairs by at least 5 points ("untied": 10 to
  13 points). The reading is in `scripts/big_reading.py`, also written before the run.

| Networks that pass | Of the others | Reading |
|---|---|---|
| 4 or 5 of 5 | | 1.58 million parameters do not stop a looped network. The number of parameters alone does not explain the failure of "untied" |
| 2 or 3 of 5 | | open |
| 0 or 1 of 5 | at least 4 memorise | a large looped network fails as "untied" does. Sharing helps in small networks only, and the claim has to say so |
| 0 or 1 of 5 | at most 1 memorises | this recipe does not suit width 256. The question of size stays open |
| 0 or 1 of 5 | 2 or 3 memorise | open |

- **What it cannot show:** the widths differ, 256 against 64. A success would leave one way out: that width, not sharing, makes the difference. Against it speaks that "loop16" learns
  at width 64. It would not show why sharing helps either.
- **Weak point:** the learning rate was chosen for width 64 and is not tuned here. A failure is therefore weaker evidence than a success.
- **Prediction:** at least 4 of 5 pass. Confidence is moderate to low, because of the learning rate.
- **Time:** about 7.5 hours per network on the Mac. The stage may be stopped and continued from the last checkpoint.
- **A trial** of 1,000 steps with seed 99, which is not in the series, ran while this was written. Training is stable, the loss falls from 0.49 to 0.22. At the end 67% on new pairs and
  0.6% on unseen GCDs, about where "loop16" and "untied" were at that step. The rules and the prediction were not changed after it.
- **An error found in `scripts/parallel.py`:** the speed measurement counted every step twice, so the promised times were half of the real ones. Training and results are not
  affected, nor is the choice of how many networks run at once.

### 1 January 2027, while the stage "big" is training: how do the networks do it?

- **Why:** the detector names no algorithm in any network that learned from answers only. It can only name what it knows. The controls since then asked what the loop is good for, not what
  the networks do. This is the main question, and it needs no new training.
- **What:** `scripts/procedure.py`, three measurements on finished networks.
  1. **Moves.** Which pairs does the network treat as the same problem? Single moves instead of whole algorithms: add (a + b, b), reflect (b - a, b), double (2a, b) with odd b, residue
     (a + 210, b) with the same GCD. Score: how often the state of the moved pair is closer to the original than that of a control pair, which has the same b, GCD, length and power of two and
     is at least as close digit by digit. 0.5 is nothing. **From 0.90 the move is a step of the network, from 0.60 it leaves a trace.**
  2. **Route.** Answers given before the right one: multiples of the GCD (numbers are reduced) or divisors of it (factors are collected)? Named if one leads the other by 20 points, both
     counted over chance.
  3. **Digit swap** of the detector, thresholds unchanged, at more loops and with one more candidate: Stein with all halvings at once.
- **Checked where the answer is known**, `results/procedure_known.json`. The thresholds were set after seeing these. Three networks shown Stein: only "double" is a step (1.00). Three shown
  subtraction: exactly "add" and "reflect" (1.00 each). The swap names all six. The same network with fresh weights: no move above 0.50. Programs that only store the input, show the answer late or
  check a list: no step. A program that keeps residues: only "residue". In the six networks other moves reach up to 0.87, so **a trace is weak evidence and is never called a step.** The
  route is weaker: "multiples" for Stein, but "unclear" for subtraction with a separate answer.
- **Tried and dropped:** exchanging a fitted part of the state that should hold one of the two numbers. It found Stein in one network that runs it (30 to 84% of answers as predicted, 1 to 8% for
  other candidates), but nothing in the larger one or in the subtraction network (3% at most). A test that misses known cases would say nothing about unknown ones.
- **Order.** Exploration: seeds 0 to 2 of "recipe1" only. Further moves may be added there, each checked on the six known networks first, in at most two rounds. What is found is written here as
  a prediction **before** the other networks are opened. Confirmation: the 7 networks of "main" and the 5 of "loop16", all reported. Confirmed means at least 10 of 12. The four networks
  that learned in "strict" and those of "big" are reported apart.

| Seeds 0 to 2 agree on | Reading |
|---|---|
| "add" or "reflect" is a step | the networks subtract |
| "double" is a step | they remove factors of two one by one |
| "residue" is a step | they check small primes separately |
| traces only, or nothing | the procedure stays unknown. What is measured is described, no name is given |
| no agreement | different networks, different procedures, or a test that does not fit |

- **What it cannot show:** the moves compare states, they do not prove that the network uses what they find. Only the swap intervenes, and it is blind if numbers are not stored digit by digit.
  Naming a procedure therefore still needs an intervention that predicts answers.
- **Seen before writing this:** everything in `results/` about these networks, among it the digit swap ("input" 44 to 55% after one loop, nothing later). The new measurements have
  **not** been run on any network that was trained on answers only.
- **Prediction for seeds 0 to 2:** the swap names nothing. No move is a step. "reflect" leaves a trace in all three, because their errors follow a - b. "residue" stays below 0.60. The route
  is not "multiples". Confidence is low, except for the swap.

### 1 January 2027, exploration on seeds 0 to 2, and the first round of further moves

- **Result of the first run** (`results/procedure_explore.json`), threshold for a step 0.90:

| | add | reflect | double | residue | swap | route |
|---|---|---|---|---|---|---|
| seed 0 | 0.92 | 0.90 (just below) | 0.87 | 0.49 | none | unclear |
| seed 1 | 0.92 | 0.96 | 0.85 | 0.52 | none | unclear |
| seed 2 | 0.93 | 0.94 | 0.86 | 0.49 | none | unclear |

- **The prediction failed in its main part.** It said that no move is a step; "add" is one in all three. Right were: swap, "residue" and route.
- **By the table this reads "the networks subtract". It is not accepted yet.** "double" is at 0.85 to 0.87 here and at 0.63 to 0.71 in networks that do subtract. Those reach 1.00 on "add"
  and "reflect", these do not. And 0.90 was set close to what Stein networks reach on "add" (0.81 to 0.87) without subtracting.
- **First round of further moves** (`--more`), checked on the known networks first (`results/procedure_known_more.json`), rules written before the run on seeds 0 to 2:
  "add exact" and "reflect exact" compare with a neighbour of the moved number instead of the usual control, so that knowing the sizes roughly is not enough. "add twice" is (a + 2b, b).
  "triple" is (3a, b), a step of no algorithm here.

| Known networks | add exact | reflect exact | add twice | triple |
|---|---|---|---|---|
| three that subtract | 1.00 | 1.00 | 1.00 | 0.62 to 0.64 |
| three that run Stein | 0.88 to 0.90 | 0.71 to 0.75 | 0.70 to 0.80 | 0.50 to 0.58 |

- **A Stein network reaches 0.90 on "add exact", so 0.90 does not separate.** Rule for this round: subtraction is supported only if "add exact", "reflect exact" and "add twice" are all at
  least 0.95 and "triple" is at most 0.70, in all three. "triple" above 0.70 means that the networks also merge pairs which no algorithm here merges, so closeness of states says less. Anything else:
  not subtraction as in the known networks, described by its numbers and not named.
- **Prediction:** not reached. "add exact" near 0.90, "reflect exact" and "add twice" near 0.80, "triple" between 0.60 and 0.70.
- **Result** (`results/procedure_explore_more.json`):

| | add exact | reflect exact | add twice | triple |
|---|---|---|---|---|
| seed 0 | 0.90 | 0.92 | 0.81 | 0.59 |
| seed 1 | 0.93 | 0.97 | 0.81 | 0.59 |
| seed 2 | 0.93 | 0.95 | 0.81 | 0.58 |

- **The rule is not met in any of the three: this is not subtraction as in the known networks.** The prediction held, except that "reflect exact" is higher than expected and "triple" just below the range.
- **What is measured:** in all three networks the states of (a, b), (a + b, b), (b - a, b) and, with odd b, (2a, b) are close, with nearly the same numbers in each network. It is not closeness of everything: "triple" is
  at 0.59 and "residue" at 0.50. "reflect" is far above the Stein networks (0.90 to 0.96 against 0.63 to 0.73), "double" above the subtracting ones (0.85 to 0.87 against 0.63 to 0.71).
- **A guess, not a finding:** a mixture of subtracting and halving, or a rule that holds for most pairs only. No program of that kind has been put through these moves yet, so it is not known
  whether one would give these numbers. The swap, the only measurement that intervenes, still names nothing.
- **Limits:** the 0.95 and 0.70 of this round were set after seeing the first run on these three networks. This is exploration. The other networks have not been opened, and the prediction for them is
  not written yet. One round of further moves is left.

### 1 January 2027, second and last round on seeds 0 to 2: programs that subtract and halve

Written before any of these programs was put through the moves.

- **Question:** does a program that both subtracts and halves give the numbers of seeds 0 to 2? No new moves; the eight of before.
- **Programs** (`--programs`), at one and two steps per loop, numbers up to 1023:
  "odd difference" (the odd part of x - y), "subtract then halve" (both in one step), "subtract or halve" (halve if a number is even, subtract if both are odd), "plus-minus" (of x + y and x - y the one
  divisible by 4, divided by 4; else halve), "both at once" (the state carries subtraction and Stein side by side), "by pair" (half of the pairs subtract, the others run Stein), and subtraction
  and Stein with strong noise, as a rule that holds only roughly. Plain remainder, subtraction and Stein are the comparison.
- **Fit:** largest gap to the mean of the three networks over the eight moves. At most 0.05 is "compatible". With this many programs one may come close by luck, so **compatible is not a name.**
- **Intervention:** the digit swap with the steps of the four new algorithms as further candidates, thresholds of the detector unchanged, on the six known networks first.
- **A procedure is named for these networks only if one program is compatible and the swap names the same one in all three.** Otherwise the procedure stays unknown, and the confirmation on
  the other twelve networks tests only the measured pattern.
- **Prediction:** no program is compatible. The nearest is one that subtracts and halves. The swap names nothing.
- **Result** (`results/procedure_programs.json`, `results/procedure_known_mixed.json`, `results/procedure_explore_mixed.json`):

| | add | reflect | double | residue | add exact | reflect exact | add twice | triple | largest gap |
|---|---|---|---|---|---|---|---|---|---|
| mean of seeds 0 to 2 | 0.92 | 0.93 | 0.86 | 0.50 | 0.92 | 0.95 | 0.81 | 0.59 | |
| both at once, two steps per loop | 0.85 | 0.99 | 0.73 | 0.50 | 0.87 | 0.98 | 0.97 | 0.61 | 0.155 |
| both at once, one step | 0.97 | 0.98 | 0.96 | 0.50 | 0.94 | 0.98 | 0.97 | 0.65 | 0.156 |
| remainder, one step | 0.97 | 0.77 | 0.69 | 0.48 | 0.99 | 0.77 | 0.96 | 0.60 | 0.181 |
| subtraction, one step | 0.99 | 1.00 | 0.72 | 0.52 | 0.99 | 1.00 | 1.00 | 0.69 | 0.188 |

- **No program is compatible** (0.05 was needed); the other programs are further away. Each of the three networks is within 0.04 of their mean. The swap with the new candidates still names all
  six known networks rightly and nothing in seeds 0 to 2: the best candidate is the untouched input (0.55, 0.45) or one subtraction (0.45), below 0.50 or without the lead.
- **The prediction held. The procedure stays unknown,** and the guess "a mixture of subtracting and halving" is not supported in any form tried. Programs that carry both operations come nearest, but not
  near. The two rounds are used up; no further moves are added on these networks.

### 1 January 2027, prediction for the twelve networks not opened yet

- **Networks:** the 7 of "main" and the 5 of "loop16". Nothing of `scripts/procedure.py` has been run on them.
- **The pattern** (`pattern` in the script). A network has it if all of these hold: "reflect exact" at least 0.85 (Stein networks: at most 0.75); "double" from 0.78 to 0.95 (subtracting: at most 0.71, Stein: 1.00);
  "add twice" at most 0.90 (subtracting: 1.00); "triple" at most 0.70; "residue" at most 0.60; the swap with all candidates names nothing. None of the six known networks has it, seeds 0 to 2 do.
  The limits were chosen with these nine networks in view.
- **Confirmed** if at least 10 of the 12 have it. Then: networks trained on answers only with this recipe arrive at the same way of treating pairs, which is neither subtraction nor Stein as in the known
  networks. It is a description, **not a name for the procedure**. With 9 or fewer: different networks do it differently, or the pattern belongs to seeds 0 to 2. "main" and "loop16" are also counted apart.
- **Prediction:** confirmed; all 7 of "main", at least 3 of "loop16". Less sure of "loop16", because these networks always ran 16 loops in training.

### 1 January 2027, the twelve networks: not confirmed, 8 of 12

`results/procedure_confirm.json`; the prediction was committed and pushed before the run (`bb26370`). The rule was not changed.

| | has the pattern | add exact | reflect exact | double | add twice | triple | residue | swap names |
|---|---|---|---|---|---|---|---|---|
| "main", 7 networks | **7 of 7** | 0.89 to 0.93 | 0.91 to 0.98 | 0.85 to 0.90 | 0.81 to 0.88 | 0.57 to 0.60 | 0.48 to 0.51 | nothing |
| "loop16", 5 networks | **1 of 5** | 0.91 to 0.97 | 0.83 to 0.96 | 0.88 to 0.90 | 0.87 to 0.89 | 0.61 to 0.63 | 0.49 to 0.50 | "input" in 4 of 5 |
| all | **8 of 12**, 10 needed | | | | | | | |
| apart: 4 networks that learned in "strict" (`results/procedure_strict.json`) | 4 of 4 | 0.90 to 0.93 | 0.91 to 0.97 | 0.86 to 0.88 | 0.80 to 0.87 | 0.58 to 0.59 | 0.48 to 0.51 | nothing |

- **By the rule: not confirmed.** The prediction was right for "main" (7 of 7) and wrong for "loop16" (at least 3 expected, 1 found) and for the total.
- **Why "loop16" fails:** in four networks the swap names "input" after the first loop (64 to 78% of answers as predicted): the two numbers still stand there digit by digit, nothing has been done yet.
  One of the four also misses "reflect exact" (0.83).
- **A flaw of the rule, seen only now:** it demanded that the swap names nothing, and "input" is a name although it is no procedure. Without the swap condition it would be 11 of 12. That is a count after
  the fact and **does not turn the result into a confirmation.**
- **What can be said:** networks trained with a random number of loops all show the pattern (7 of 7, as predicted). Those that always ran 16 loops differ at least in the first loop.
  The procedure is still unknown.
- **A trace for later, not a finding:** in all five "loop16" networks the swap after loop 2 fits one subtraction in 46 to 52% of cases, by chance 11 to 14%. The detector asks for 50% and a lead over the others, and "input" leads.
  These networks are now opened, so a claim about it needs new ones.

### 2 January 2027, exploration: what do the "loop16" networks hold after the first loops?

- **Why:** the trace above, one subtraction in 46 to 52% of the swaps after loop 2. Only the five "loop16" networks are used, all opened before. This is exploration.
- **Why a new script** (`scripts/first_loops.py`): the swap of the detector scores every candidate on its own cases, so two candidates can share their hits. Here all candidates are scored on the same swaps, and two
  are compared **only where they predict different answers.**
- **Candidates for what the state holds digit by digit:** the input (a, b); the difference with the smaller, the larger, the first or the second number; the sum with the first or the second; two subtractions; one
  division with remainder; one and two steps of Stein. Loops 1 to 4. Also counted: how often the answer is that of one of the two original pairs.
- **Known networks first:** those that subtract must give the difference, those that run Stein must give Stein.
- **Then** what is found is written here as a prediction for the networks of "big", which also always run 16 loops and have not been opened with any of these methods.
- **Prediction:** after loop 1 the input. After loop 2 the difference beats the input where they disagree, but stays below 60% of those cases.
- **The measurement was changed twice after seeing the "loop16" networks.** At first answers of 1 and then powers of two were counted. Both agree by themselves: small glued numbers nearly always give 1, and a power of two stands in
  the low digits whatever the network does. Counted that way, "two subtractions" after loop 3 also seemed to win. It does not any more. Steps 1 to 6 of each algorithm and "the state holds the answer" were added as rivals.
- **Known networks** (`results/first_loops_known.json`): all six are named rightly, with the number of the step, after each of the loops 1, 2 and 3: 18 of 18. The step they are at predicts 43 to 93% of the answers, any other candidate at most 39%.
  So a candidate is **named** if it beats every rival by two standard errors where they disagree and predicts at least 40%; with less than 40% it is only **nearest**.
- **Result for "loop16"** (`results/first_loops_loop16.json`), the same in all five networks:

| after loop | wins | answers as predicted | by chance | |
|---|---|---|---|---|
| 1 | the input | 42 to 70% | 8 to 12% | named |
| 2 | one subtraction, abs(a - b) and the smaller number | 22 to 29% | 5 to 6% | nearest, not named |
| 3 | none | | | |

- **Reading:** after loop 2 the state is closer to one subtraction than to anything else tried, also closer than to Stein, a remainder, a sum, or the difference with any other partner. But it explains only a quarter of the swaps.
  Networks that do subtract reach 80 to 93% there, and even a candidate that is one step off reaches up to 39% in them. So a first step of subtraction is a **lead, not a finding.** After loop 3 the state no longer fits any candidate.
- **The prediction** was right that the input comes first and that the difference beats it after loop 2 while staying below 60%.

### 2 January 2027, prediction for the networks of "big"

- **Networks:** the five of "big" (width 256, always 16 loops), once all five are finished. Nothing of `scripts/first_loops.py` or `scripts/procedure.py` has been run on them. Their accuracy so far has been seen.
- **Rule:** `winner` in `scripts/first_loops.py`, unchanged. Confirmed if in at least 4 of 5 networks the input wins after loop 1 **and** one subtraction wins after loop 2, named or nearest. Networks below 95% on new pairs do
  not count; with fewer than four left there is no conclusion.
- **If confirmed:** networks that always run 16 loops begin with something closest to one subtraction, in two sizes. Still no name for the whole procedure. **If not:** it belongs to the small networks.
- **Prediction:** confirmed, one subtraction nearest and not named. Confidence is moderate at best: a network 16 times as large may do more in one loop.
