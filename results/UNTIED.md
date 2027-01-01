# Same depth without weight sharing, 31 December 2026

Five seeds, answers only, numbers up to 1023, 50,000 steps. The same 32 layers as 16 loops of the looped
network, but every layer has its own weights. 75 to 83 minutes per network on an Apple M5 Pro GPU.

| Network | Seed | Test accuracy | Averaged over GCD 1..30 | Unseen GCD | Training pairs | Detector |
|---|---|---|---|---|---|---|
| no sharing | 0 | 73.6% | 46.8% | 12.9% | 85.1% | not learned |
| no sharing | 1 | 72.2% | 43.3% | 10.5% | 82.6% | not learned |
| no sharing | 2 | 76.9% | 51.5% | 15.4% | 88.6% | not learned |
| no sharing | 3 | 73.1% | 46.3% | 11.6% | 86.3% | not learned |
| no sharing | 4 | 74.3% | 46.2% | 12.6% | 85.4% | not learned |
| looped (`RECIPE1.md`) | 0 to 2 | 98.4 to 99.2% | 99.2 to 99.7% | 94.4 to 96.6% | 98.3 to 99.0% | undetermined |
| *divisor list {2, 3}* | | *92.7%* | *46.2%* | *0%* | | |

"Training pairs" is accuracy on a sample of pairs the network was trained on, from the last line of the log.

![learning curves](untied_summary.png)

## Decision

The prediction in `PROTOCOL.md` was that the network without sharing is clearly worse on unseen GCDs.
**It holds for all five seeds**: 10 to 15% against 94 to 97%. The ranges do not come near each other. The
title of the work stays, and the main series is next.

## What can be said

- **In this recipe, the network with shared weights generalises and the one without does not.** The new
  range of numbers alone is not enough.
- **It partly memorises.** It is better on pairs it was trained on (83 to 89%) than on new ones
  (72 to 77%). The looped network shows no such gap.
- **It loses to a divisor list on ordinary pairs**: 72 to 77% against 92.7% for {2, 3}.

## What cannot be said

- **That sharing weights is the cause.** Two more things differ:
  1. Size: 1.59 million parameters against 0.10 million. More parameters make memorising easier.
  2. Loss: always after loop 16, against a random loop from 4 to 16 for the looped network. The looped
     network is therefore also trained to have an answer early.
- **That a network without a loop cannot learn this.** In four of five seeds the averaged score was
  still rising slowly over the last 10,000 steps, and the recipe was chosen on looped networks. Nothing was tuned for this one.

Two controls would separate the reasons: a looped network with the loss always after loop 16, which
differs from this one only in sharing, and a network without sharing with about 0.10 million parameters.

Later: both controls have been run, see `LOOP16.md` and `SMALL.md`. The second cannot answer the question, see `NARROW.md`.
