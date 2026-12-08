# Baselines: predicting the final loss from the start of a run

Test in this pack: each method sees the first 20% of a run's training-loss trace (32 chunk means per run) and predicts the final loss. Two scores, both from the analysis summaries:

- **Error:** median absolute difference between the prediction and the mean training loss over the last 1/32 of the run, over 3,512 reused cosine runs.
- **Regret:** inside each sweep (same schedule, length and settings; learning rate and width vary, 107 sweeps), the final validation loss of the run the method ranks first, minus the sweep's best final validation loss; median over sweeps.

| # | Method | Source | What it predicts | How it is scored here | Error at 20% | Regret at 20% |
|---|---|---|---|---|---|---|
| 1 | Current loss, as used by successive halving and Hyperband | Jamieson and Talwalkar 2016 (arXiv:1502.07943); Li et al. 2017 (arXiv:1603.06560) | Runs keep their order; the final loss equals the current loss | Last chunk of the prefix | 0.615 | 0.021 |
| 2 | Power law in steps, learning-curve extrapolation | Domhan et al. 2015 (IJCAI); Kadra et al. 2023 (arXiv:2302.00441) | L(t) = E + A t^-a | Fitted on the prefix, alpha on a 50-point grid, A >= 0 | 0.286 | 0.038 |
| 3 | Schedule-aware loss curve, all terms on the prefix | Tissue et al. 2024 (arXiv:2408.11029) | L = L0 + A S1^-a - C S2 (S1 learning-rate area, S2 annealing area) | All four terms fitted on the prefix, C >= 0 | 35.4 (breaks: the annealing term is not fixed by the prefix) | 0.976 |
| 4 | Same form, annealing term from finished reference runs | Tissue et al. 2024 (arXiv:2408.11029) | Same | C = median C of full-curve fits of runs with the same schedule and length and another width; L0, A, a fitted on the prefix | 0.230 | 0.027 |
| 5 | Shape collapse: current loss times the reference ratio | Bergsma et al. 2025 (arXiv:2509.25087) | Curves of one schedule have the same shape after normalising by the final loss | Current loss x median (final / loss at the same share) over the same reference runs | 0.175 | 0.026 |

Not scored: the multi-power law of Luo et al. 2025 (arXiv:2503.12811) and the temporal scaling law of Xiong et al. 2024 (arXiv:2404.17785); both fit more terms than a 6-point prefix fixes. Open question 7 in the IDEAS file scores the first with reference runs.

The same five methods on the matched new grid (4 schedules, 208 runs) are in the paper's Table 1.
