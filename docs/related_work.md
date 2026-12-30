# Related work

Checked on 30 December 2026. A search cannot prove absence: repeat it before publishing.

**Closest on the task**

- Charton, *Learning the greatest common divisor: explaining transformer predictions*, ICLR 2024,
  [arXiv:2308.15594](https://arxiv.org/abs/2308.15594). Ordinary transformers, answers only. They
  learn a list of divisors rather than Euclid. Source of our H0.
- *Mechanistic Interpretability Circuit Atlas*, entry
  [gcd-euclid](https://github.com/jc1122/mechanistic-interpretability-circuit-atlas/blob/main/entries/gcd-euclid.md)
  (author "jc1122", not peer reviewed, [doi:10.5281/zenodo.24209450](https://doi.org/10.5281/zenodo.24209450)).
  Ordinary transformers without loops, 5 to 8 bit numbers given as whole tokens. Shown the steps of
  subtractive Euclid, networks learn it. Shown answers only, the one analysed relied on parity and
  divisibility by 3. Step variables were decodable, but changing them hardly moved the answer. That is
  why our verdict needs an intervention with an exact prediction.
- *Models That Prove Their Own Correctness*, [arXiv:2405.15722](https://arxiv.org/abs/2405.15722).
  Uses GCD with and without step annotations.

**Closest on the method**

- *When Does Recurrence Become an Algorithm?*, [arXiv:2607.20594](https://arxiv.org/abs/2607.20594).
  Asks the general question for group products and parity: tying weights moves training from a
  parallel to a step-by-step solution. Loop schedules follow input length, and targets exist at every
  position. No GCD.
- *Beyond the Training Horizon*, [arXiv:2609.33144](https://arxiv.org/abs/2609.33144). Looped
  transformers with final-answer supervision on chains of operations; length sets the step count.
- *Inside the Loop*, [arXiv:2610.24135](https://arxiv.org/abs/2610.24135). Answer-only looped networks
  on permutation traversal, studied with probes and patching.
- *Transformers Learn Two Competing Sorting Algorithms*, [arXiv:2610.26974](https://arxiv.org/abs/2610.26974).
  Two solutions to one task, chosen largely by initialisation. No loops.

**Hand-written weights, for contrast**

- *Looped Weight-Space Programming*, [arXiv:2612.41432](https://arxiv.org/abs/2612.41432), and
  *Interpretable weight-space programming*, [arXiv:2611.18114](https://arxiv.org/abs/2611.18114):
  algorithms written into weights, not learned.

**Foundations**: Dehghani et al., *Universal Transformers*, [arXiv:1807.03819](https://arxiv.org/abs/1807.03819);
Schwarzschild et al., *Can You Learn an Algorithm?*, [arXiv:2106.04537](https://arxiv.org/abs/2106.04537).

## What appears to be new here

1. GCD with a looped network trained on answers only.
2. A task whose step count is **hidden in the values**: two pairs of equal length can need 2 or 89
   steps, and each candidate algorithm orders the same pairs differently. So the pattern of solve
   times identifies the algorithm, not merely the presence of iteration.

What we may not claim: being first to ask whether looped networks learn algorithms.
