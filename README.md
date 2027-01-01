# Will a Looped Transformer Rediscover Euclid?

*Algorithm selection for GCD from answers alone*

[Русская версия](README.ru.md)

A network can be right for the wrong reason. For the greatest common divisor this is easy to
see: checking divisibility by 2, 3, 5 and 7 is right for about 97% of random pairs, and it is
not an algorithm. Ordinary transformers trained on answers learn just such a list of divisors
([Charton, 2024](https://arxiv.org/abs/2308.15594)).

Euclid's algorithm repeats one step as many times as the numbers require. An ordinary
transformer has a fixed number of layers. A **looped** one applies the same block again and
again, so the algorithm fits. We never show it the steps, only pairs and answers.

**Which procedure does it end up with: Euclid, subtraction, Stein's binary method, a list of
divisors, or something else?**

## Why GCD

The number of steps is hidden in the values, not in the length of the input, and each
algorithm finds different pairs hard:

| Pair | Euclid with remainder | Subtraction | Stein |
|---|---|---|---|
| 267, 165 | 9 | 10 | 7 |
| 267, 264 | **2** | **89** | 10 |

So the pattern of *when* a network gets each pair right tells which algorithm it runs.

Subtraction counts as rediscovering Euclid too: in the *Elements* (VII, 2) the smaller number is
subtracted again and again. Division with remainder is the later shortcut.

## Status

The main series is finished. The networks do find a way that carries over to withheld GCDs, but **which one is still open**. What exists so far:

- The detector names the algorithm in 180 of 180 checks on known programs, traps included, and in
  a real network that has to run Stein's algorithm.
- First full-size runs, one seed each: trained on answers only, a network memorises its examples and
  reaches 84% on new pairs, below a simple {2, 3} divisor list (93%). The same kind of network that is
  also shown the subtraction steps reaches 100%, and answers before the subtraction ends. See
  [results/FEASIBILITY.md](results/FEASIBILITY.md) and the earlier [results/PILOT.md](results/PILOT.md).
- **On numbers up to 1023, answers alone are enough.** Three networks of three reach 98 to 99%, and 94 to 97%
  on four GCDs withheld from training. Their multiples, such as 22 for 11, were still shown, so this rules out a list
  of known GCDs but not checking every prime separately. They agree on which pairs are hard, but the procedure
  matches none of the algorithms we know. See [results/RECIPE1.md](results/RECIPE1.md).
- **The same depth without the loop** (five networks): 72 to 77% on new pairs, 10 to 15% on unseen GCDs. This network
  also has 16 times the parameters and a different loss schedule, so the loop is not yet proven to be the reason.
  See [results/UNTIED.md](results/UNTIED.md).
- **Main series, seven new looped networks:** 97 to 99% on new pairs. Six of seven reach 94 to 98% on unseen GCDs, one stays at 85%,
  so the prediction that all seven pass 90% failed. The detector names no algorithm. See [results/MAIN.md](results/MAIN.md).
- **All seven make the same odd mistake**, predicted from the first three networks: if the GCD is 1 and the numbers differ
  by 6, 12 or 24, the answer is 3 in 57 to 73% of cases, but almost never if they differ by 3, 96 or 192. A later
  check found a simple reason: in the training data, 3 is the more frequent answer for such differences. Networks that did not learn make the same
  mistake, so it says little about the procedure. See [results/MISTAKE.md](results/MISTAKE.md).
- **Stricter test, multiples of 11, 13 and 19 withheld as well: inconclusive.** Two of three networks did not learn even the ordinary task.
  The third is right on 68% of pairs with GCD 11, 13 or 19, too often for checking primes one by one, but it is one network.
  See [results/STRICT.md](results/STRICT.md).
- **Seven more seeds of the stricter test:** three learned the task, and all three are right on 76 to 84% of pairs with GCD 11, 13 or 19, primes
  they had no example of. Checking primes one by one cannot do that. The other four did not learn at all, while with the usual split
  all ten networks did. See [results/STRICT_MORE.md](results/STRICT_MORE.md).
- **Control for the loop:** with the loss always after loop 16, as in the networks without sharing, all five looped networks still reach 99% on
  new pairs and 97 to 98% on unseen GCDs. So the random number of loops is not the reason. Sharing the weights also makes the network
  16 times smaller, so size had to be checked separately, see the next point. See [results/LOOP16.md](results/LOOP16.md).
- **Is it just the size? Not answered yet.** Networks without sharing, cut to the size of the looped one (0.10 million parameters, width 16), did not learn the task, 0 of
  5. But looped networks of the same width did not learn it either, 0 of 5, so this comparison says nothing about sharing. What stands is the comparison at width 64: with
  shared weights 5 of 5, without 0 of 5. See [results/SMALL.md](results/SMALL.md) and [results/NARROW.md](results/NARROW.md).
- **How they do it: still unknown.** Measured was which pairs a network treats as the same problem. The first ten networks trained on answers only all give nearly the same picture: (a, b), (a + b, b), (b - a, b) and
  (2a, b) with odd b lie close together. It fits neither networks that subtract, nor those that run Stein, nor any of 21 programs tried. The prediction that at least 10 of 12
  further networks show it failed: 7 of 7 in the main series, but 1 of 5 among those that always ran 16 loops. Rules, prediction and numbers are in [PROTOCOL.md](PROTOCOL.md).
- Next: five looped networks as large as the ones without sharing, 1.58 million parameters, to see whether size is what stops them.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests                              # everything, a few minutes at most
python scripts/calibrate.py                            # detector on programs with a known algorithm
python scripts/experiments.py --bench                  # hours needed on this machine
python scripts/experiments.py --stage feasibility      # first real runs
python scripts/collect.py --root runs                  # table and figure
```

On a Mac, everything at once, using the GPU and the CPU cores together:

```bash
bash scripts/mac.sh                # environment, tests, commit and push, first real runs
```

`scripts/parallel.py` measures the machine and trains several networks side by side. On a GPU in the browser: [notebooks/colab.ipynb](https://colab.research.google.com/github/weissv/looped-euclid/blob/main/notebooks/colab.ipynb).

## What is where

| | |
|---|---|
| `PROTOCOL.md` | hypotheses, predictions and stopping rules, fixed before the main runs |
| `euclid/algorithms.py` | reference algorithms and step counts |
| `euclid/simulators.py` | known programs disguised as networks, including traps |
| `euclid/detector.py` | three tests that name the algorithm |
| `euclid/model.py`, `train.py` | the looped transformer and a resumable trainer |
| `scripts/parallel.py`, `mac.sh` | train on the whole machine, resumable |
| `scripts/modal_run.py` | the same runs on rented GPUs |
| `scripts/probes.py` | wider canvas, replaced input, the error pattern |
| `scripts/first_loops.py` | which numbers a network holds, digit by digit, after its first loops |
| `scripts/procedure.py` | which pairs a network treats as the same problem, and which way its early answers go |
| `scripts/one_step.py` | how deep a block must be to hold one step of each algorithm |
| `docs/related_work.md` | what has been done before, and what we may not claim |

MIT License.
