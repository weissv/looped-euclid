# Feasibility stage, 30 and 31 December 2026

Three networks, one seed each, 50,000 steps, numbers 1..255 in base 2, about 100,000 parameters.
Trained on an Apple M5 Pro GPU, about 40 minutes per network. Test pairs were never trained on.

| Network | Test accuracy | Averaged over GCD 1..30 | Unseen GCD | Detector |
|---|---|---|---|---|
| answers only | 83.7% | 56.7% | 8.4% | not learned |
| shown subtraction, separate answer | 100% | 100% | 97.3% | subtractive steps, early answer |
| shown Stein, answer = last step | 100% | 100% | 100% | **stein** |
| *divisor list {2, 3}* | *92.6%* | *48.0%* | *0%* | |

![learning curves](feasibility_summary.png)

## Decision

The rule in `PROTOCOL.md` asks the answer-only network to beat the {2, 3} list on both scores. It beats
the averaged score and loses the ordinary one. **The main series does not start.**

The likely reason is memorisation: accuracy on training pairs is 100%, on new ones 84%. There were only
51,599 training pairs, so each was seen about a thousand times on average. Recipe change 1 removes
that option: numbers up to 1023 give 826,837 training pairs, and everything else stays the same.

## Other observations

- **The detector passes on a full-size control.** For the Stein network, solve time follows Stein's
  steps exactly (rho 1.00), and the digit swap names the same algorithm (73%, chance 14%).
- **The pilot observation came back.** The network shown subtraction uses the subtraction states
  (98% hits, chance 12%) but does not wait for the end: half of the diagnostic pairs are solved by loop 3.
- **Larger numbers remain hard.** Outside the training range all three do worse than the {2, 3, 5, 7}
  list: on 256..511 at best 86% against 87%, on 512..1023 at best 77% against 86%.
