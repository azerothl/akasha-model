---
title: Evaluation results and limits
description: What the v0.4.0 benchmarks measure and where the numbers apply.
sidebar_position: 50
tags: benchmarks, limits
---

# Evaluation results and limits

| Evaluation | Result | Scope |
|---|---|---|
| Prepared byte state | CPU p95 fell from 2.83 to 2.37 ms for 16 questions, with identical probabilities in the paired run. | Repeated requests on the measured workstation with the calibrated byte v4 checkpoint. |
| Explicit Choice uncertainty | The byte checkpoint recognized 2 of 6 absent-candidate rows and 4 of 12 insufficient-context rows. | Authored controls. Run representative held-out tests before relying on these statuses. |
| Verified evidence | The lexical cases returned all four expected references, with no extras. | Six authored text cases. JSON pointers have separate unit tests. |
| Passage ranking | At 12 candidates, input BM25 scored 0.659 nDCG@10, within-pool BM25 0.681, and the local cross-encoder 0.611. | 24 bilingual questions based on the public documentation. |
| Static interface captures | The learned profile reached 100% on both tasks across the 72 held-out captures. | Generated layouts, palettes, languages and resolutions for the demo profile. |
| BERT MASK mix sensitivity | The candidate reached 75.9% Choice, 92.5% Score and 100% Noul. Numeric perturbation reduced those scores by 9.2, 17.2 and 13.2 points. | 174 held-out synthetic Option A sessions. |

The typed-decision pilots include Cranfield reranking, a comparison of canonical and original option order, and transfer experiments with Brier score and negative log-likelihood. They give reproducible examples of how to split data and measure latency. For tool authorization, use independent calibration and test families and record what the host vetoed. Production acceptance threshold validation remains open.

- [Local feature benchmarks and commands](https://github.com/azerothl/akasha-model/blob/main/docs/typed-decision-api.md#reproducing-the-evaluations)
- [Decision pilots and held-out comparisons](https://github.com/azerothl/akasha-model/blob/main/docs/typed-decision-pilots.md)
- [Mix checkpoint experiment](https://github.com/azerothl/akasha-model/blob/main/docs/mix-mask-train.md)
