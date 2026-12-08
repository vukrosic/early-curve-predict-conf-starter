# Early Loss Picks Too-High Learning Rates Under Flat Schedules, Not Decaying Ones

## Abstract

The run with the lowest loss after 20% of training has the right learning rate when the schedule decays from the start, and too high a rate when the schedule stays flat. Xiong et al. (2024) predict later loss from early training to compare settings; we ask when the plain current loss is enough and which way it fails, in small-scale runs under four schedules. Early on the schedules barely differ, so the same rate leads under all four. Under cosine and linear decay it is the best final rate or one step from it. Under a constant rate it is too high in 10 of 11 learning-rate sweeps, and the bias lasts past 80% of the run; under warmup-stable-decay it is as frequent but gone by mid-run. A power-law fit lowers the cost of the wrong pick under flat schedules and raises it under decaying ones. For the final loss value, the current loss scaled by finished runs of another width beats power-law and schedule-aware fits. Main limit: 41k-7.4M parameters, 32-point training-loss curves, rates 2x apart, no GPU check.

![](figs/fig1.png)

**Figure 1.** Picking the learning rate by the loss at 20% of the run favors too-high rates under flat schedules, not decaying ones; weakest case: cosine still picks too high in 4 of 11 sweeps at 20%. (a) Training loss minus the training loss of the run with the lowest final validation loss, for 4 rates under a constant schedule (width 32, 200 steps); dots mark 20% of the run, where rate 0.02 leads but rate 0.01 ends best. (b) Share of the 11 learning-rate sweeps per schedule (same length and width, 4-6 rates, 2x apart) in which the rate with the lowest current loss is higher than the rate with the lowest final validation loss, against the share of the run seen. Dashed: 210 reused cosine sweeps with rates closer together. (c) Median absolute error of the predicted final loss on the 208 new runs; the reference ratio is the current loss times the final-to-current loss ratio of finished runs of another width.

## 1 Introduction

Tuning a learning rate by full runs is expensive, so many searches judge runs early. Successive halving and Hyperband train many settings briefly and keep the ones with the lowest current loss (Jamieson and Talwalkar 2016; Li et al. 2018). Curve fitting goes one step further and extrapolates each curve to the end (Domhan et al. 2015; Xiong et al. 2024). Both assume that the early loss contains the ranking of the final loss.

The learning-rate schedule puts that assumption at risk. A decaying schedule lowers the rate during the run, and the final loss depends on how the rate falls (Tissue et al. 2024; Luo et al. 2025). At 20% of a run, cosine, linear decay, warmup-stable-decay (WSD) and a constant rate have barely diverged, yet they end with different best rates.

We take 208 new runs under these four schedules and 3,512 reused cosine runs, all with their training-loss curves, and predict each run's end from the first 10-80% of its curve. We find:

1. **Under decaying schedules the current loss already picks the right rate.** At 20% of the run, the rate with the lowest current loss is the best final rate or one step above it; mean regret is 0.002 under cosine and 0.005 under linear decay. Curve fits do not beat it (Section 3.1).
2. **Under flat schedules it picks too high a rate.** The same rate leads at 20% under all four schedules, but under a constant rate the best final rate is 2-4x lower in 10 of 11 sweeps, and the bias lasts past 80% of the run. Under WSD it is 2x lower in 9 of 11 sweeps at 20% and gone by mid-run (Section 3.2).
3. **A power-law fit trades one error for the other.** It lowers the regret of the pick under constant and WSD schedules (0.033 to 0.019 and 0.022 to 0.009) and raises it under cosine and linear decay (Section 3.3).
4. **For the final value, scale the current loss by finished runs.** The current loss times the final-to-current ratio of finished runs of another width has a median error of 0.082 at 20%, against 0.236 for a power law and 0.176 for the schedule-aware form of Tissue et al. (2024) (Section 3.4).

Who it is for: anyone who stops runs early to pick a learning rate, or who wants a final-loss estimate from a partial run.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, a SwiGLU MLP, no biases and an untied output head. Muon (5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains. One learning rate drives both. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens, 128-token windows and batch 8. Every run has 5% warmup and then one of four schedules: constant; cosine decay to zero; WSD, constant until the last 20% of steps and then linear decay to zero (Hägele et al. 2024); and linear decay to zero from the end of warmup.

**Curves.** Each run stores its training loss as 32 chunk means: chunk j is the mean training loss over steps j·T/32 to (j+1)·T/32 of a T-step run. A prefix of share f is the first round(32f) chunks, so at f = 20% a predictor sees 6 numbers. The final validation loss is measured on 65,536 held-out tokens after the last step.

**Runs.** The new grid has 208 runs: 2 layers, 1 head, widths 16-64 (41k-238k parameters), 100 and 200 steps (plus 400 steps at width 32), 4 or 6 learning rates per sweep spaced 2x apart (0.003-0.096), under all four schedules. It forms 11 learning-rate sweeps per schedule. The reused set has 3,512 cosine runs taken from other small-scale studies with the same model, code and data: widths 16-512, 1-8 layers, 75-2,000 steps, 36.9k-7.4M parameters, half of them without QK-norm and many near the largest stable learning rate. Inside each of its 107 sweeps the learning rate and the width vary; split by width, it has 210 learning-rate sweeps, with rates closer together than in the new grid. Runs that diverged, stopped early or repeated their data are left out.

**Predictors.** Each predictor sees only the prefix of the run it predicts. (1) Current loss: the last chunk of the prefix, the rule behind successive halving and Hyperband (Jamieson and Talwalkar 2016; Li et al. 2018). (2) Power law in steps, L(t) = E + A·t^(-a), fitted by least squares with a on a 50-point grid and A ≥ 0 (Domhan et al. 2015; Kadra et al. 2023). (3) The schedule-aware form of Tissue et al. (2024), L = L0 + A·S1^(-a) - C·S2, where S1 is the area under the learning-rate curve so far and S2 its annealing area. Fitted on the prefix alone, C is not fixed, because most schedules have not started to decay; we therefore take C from reference runs (below) and fit L0, A and a on the prefix. (4) Reference ratio: the current loss times the median ratio of final loss to loss at the same share in the reference runs. This uses the observation of Bergsma et al. (2025) that curves of one schedule have nearly the same shape once divided by their final loss. Reference runs are the finished runs with the same schedule and length and a different width. A fifth method, the Tissue form with all four terms fitted on the prefix, is in the baselines table; it fails (median error 35 at 20%).

**Scores.** Value error: median absolute difference between the predicted and the true mean training loss of the last chunk. Ranking: inside each learning-rate sweep (same schedule, length and width, at least 4 rates), the rate a predictor ranks first against the rate with the lowest final validation loss. We report the share of sweeps where the picked rate is too high, the median Spearman correlation between predicted and true final losses, and regret, the final validation loss of the picked run minus the best one.

## 3 Results

### 3.1 Under decaying schedules the current loss already picks the right rate

| Schedule | Leader too high, current loss | Leader too high, power law | Regret, current loss | Regret, power law | Regret, Tissue form | Spearman, current loss |
|---|---|---|---|---|---|---|
| Constant | 10/11 | 9/11 | 0.033 | 0.019 | 0.037 | 0.14 |
| WSD | 9/11 | 4/11 | 0.022 | 0.009 | 0.025 | 0.40 |
| Linear decay | 3/11 | 2/11 | 0.005 | 0.014 | 0.006 | 0.94 |
| Cosine | 4/11 | 1/11 | 0.002 | 0.012 | 0.007 | 0.94 |

**Table 1.** Learning-rate sweeps of the new grid, judged at 20% of the run. Leader too high: sweeps in which the predictor's top rate is above the rate with the lowest final validation loss. Regret: final validation loss of the picked run minus the best one, mean over the 11 sweeps. Spearman: median rank correlation between the current loss and the final validation loss. The reference ratio ranks a fixed-width sweep exactly like the current loss. Weakest setting: in 2-4 of 11 sweeps per schedule the best rate sits at the edge of the rate grid.

Under cosine and linear decay the rate that leads at 20% ends best or one 2x step above best, and the wrong picks cost little (Table 1). The reused cosine set confirms this over a wider range: on its 107 sweeps the current loss reaches a median Spearman of 0.94 and a median regret of 0.021 at 20%, against 0.77 and 0.038 for the power law and 0.91 and 0.027 for the Tissue form with reference annealing (Figure 2a). With rates closer together the reused sweeps still show a small high bias: in 65% of the 210 fixed-width sweeps the leader at 20% is one step (a factor of about 1.4) above the best rate, costing a median 0.015. By 40% of the run the current loss is right in nearly every sweep under both decaying schedules.

![](figs/fig2.png)

**Figure 2.** The current loss ranks decaying-schedule sweeps as well as any fit, and the power law is worse; under flat schedules the power law has the lowest regret. (a) Median regret of the setting each predictor ranks first, over 107 reused cosine sweeps in which learning rate and width vary, against the share of the run seen. (b) Mean regret at 20% over the 11 fixed-width learning-rate sweeps per schedule of the new grid; colors as in (a).

### 3.2 Under flat schedules it picks too high a rate

At 20% of the run the rate with the lowest current loss is the same under all four schedules in 31 of 33 paired sweeps (same length and width), because the four learning-rate curves are still close (Figure 1a). Through 80% of the run a WSD run and a constant run are the same run. The best final rate is not the same: under cosine and linear decay it is a median 2x the best rate under a constant schedule. So the shared early leader matches the decaying schedules and overshoots the constant one. Under a constant rate the leader is 2x too high in 6 sweeps and 4x too high in 4; all 7 sweeps whose best rate is inside the grid overshoot. Panel (b) of Figure 1 shows how long this lasts: under a constant rate the leader is still too high in 3 of 11 sweeps at 80% of the run, while under WSD the bias falls from 9 of 11 at 20% to 0 at 50%. The constant-schedule bias falls over 7 prefix shares rather than in one jump.

### 3.3 A power-law fit trades one error for the other

A power law in steps, fitted to the first 20% of each curve, extrapolates the flattening of fast high-rate curves, and so picks lower rates. Under WSD this cuts too-high picks from 9 to 4 of 11 sweeps and the regret from 0.022 to 0.009; under a constant rate the regret falls from 0.033 to 0.019, though 9 of 11 picks remain too high (Table 1). Under decaying schedules the same fit costs more than it saves: regret rises from 0.002 to 0.012 under cosine and from 0.005 to 0.014 under linear decay. On the reused cosine sweeps its mean regret is 0.20 against 0.025 for the current loss, because a few fits extrapolate far off. A practical rule follows: rank by the current loss when the schedule is already decaying, and fit a power law or wait for half of the run when it is flat.

### 3.4 For the final value, scale the current loss by finished runs

Predicting the number itself is a different task. The current loss sits 0.62-0.66 above the final loss at 20%, so it is useless as a value. The power law reaches a median error of 0.236 on the new runs and 0.286 on the reused runs. The Tissue form needs its annealing coefficient from reference runs: fitted on the prefix alone it breaks, with median errors of 0.89 on the new runs and 35 on the reused ones, because most schedules have not started to decay by then. With the coefficient from reference runs it reaches 0.176 and 0.230. The reference ratio, which multiplies the current loss by the median final-to-current ratio of finished runs with the same schedule and length and another width, reaches 0.082 and 0.175, the lowest of all methods at every prefix share (Figure 1c) and in every schedule (0.056-0.123). Errors grow with width for every method, from 0.17 at width 16 to 0.38 at width 512 for the reference ratio (Figure 3).

![](figs/fig3.png)

**Figure 3.** Every predictor's error grows with model width; the reference ratio stays lowest at every width, and the weakest point is width 512 (31 runs), where it errs by 0.38. Median absolute error of the predicted final loss at 20% of the run, by width, over the 3,512 reused cosine runs; widths with at least 30 runs.

## 4 Related work

Closest paper: Xiong et al. (2024), who fit a temporal scaling law to the loss of large language models over steps and predict later loss from an early part of training, so that hyperparameters can be compared without full runs. Tissue et al. (2024) and Luo et al. (2025) fit whole loss curves with terms for the learning-rate area and its decay, and predict the curve under other schedules; both need the decay part of a curve to fix the decay term. Bergsma et al. (2025) show that loss curves of one model family collapse onto one shape and use it to predict final loss and to stop bad runs early; for early stopping they find the current loss works early in training and extrapolation later. Learning-curve extrapolation for hyperparameter search goes back to Domhan et al. (2015), with Bayesian and power-law versions by Adriaensen et al. (2023) and Kadra et al. (2023). Successive halving and Hyperband (Jamieson and Talwalkar 2016; Li et al. 2018) keep the runs with the lowest current loss. Wu et al. (2018) show that judging learning-rate schedules over a short horizon favors decaying the rate too soon. The gap this paper takes: none of these splits the current loss against curve fits by schedule and by prefix share for picking the learning rate, or reports which way the early pick is wrong.

## 5 Limits and open questions

- **Small scale.** 41k-238k parameters in the new grid and 36.9k-7.4M in the reused set, up to 2,000 steps, one dataset, CPU only; no GPU check has been run.
- **Coarse rate grid.** New sweeps have 4-6 rates 2x apart, so "too high" means one or two grid steps; in 2-4 of 11 sweeps per schedule the best rate sits at the grid edge.
- **Training-loss curves.** Each curve is 32 chunk means of the training loss, so at 10% a 100-step run gives 3 points; validation curves were not stored.
- **Few sweeps per schedule.** 11 per schedule in the new grid; the reused set is cosine only and comes mostly from a study near the largest stable learning rate.
- **No Adam-only row.** All runs use Muon on the block matrices and Adam on the rest with one shared learning rate; we do not claim the bias is specific to Muon.
- **Reference runs.** The reference ratio and the Tissue form need finished runs of the same schedule and length.
- **Run time.** The new runs took a median 11 s each on a shared 4-core server (up to 28 s for 400 steps), above the 10 s target.

Open questions, each with a run command, ship with the code.

## References

- Adriaensen, S., Rakotoarison, H., Müller, S. and Hutter, F. Efficient Bayesian learning curve extrapolation using prior-data fitted networks. NeurIPS 2023. arXiv:2310.20447.
- Bergsma, S., Zhang, B. C., Dey, N., Muhammad, S., Gosal, G. and Hestness, J. Scaling with collapse: efficient and predictable training of LLM families. arXiv:2509.25087, 2025.
- Domhan, T., Springenberg, J. T. and Hutter, F. Speeding up automatic hyperparameter optimization of deep neural networks by extrapolation of learning curves. IJCAI 2015.
- Hägele, A., Bakouch, E., Kosson, A., Ben Allal, L., Von Werra, L. and Jaggi, M. Scaling laws and compute-optimal training beyond fixed training durations. arXiv:2405.18392, 2024.
- Jamieson, K. and Talwalkar, A. Non-stochastic best arm identification and hyperparameter optimization. AISTATS 2016. arXiv:1502.07943.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L. and Bernstein, J. Muon: an optimizer for hidden layers in neural networks. github.com/KellerJordan/Muon, 2024.
- Kadra, A., Janowski, M., Wistuba, M. and Grabocka, J. Scaling laws for hyperparameter optimization. NeurIPS 2023. arXiv:2302.00441.
- Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A. and Talwalkar, A. Hyperband: a novel bandit-based approach to hyperparameter optimization. JMLR 18, 2018. arXiv:1603.06560.
- Luo, K., Wen, H., Hu, S., Sun, Z., Liu, Z., Sun, M., Lyu, K. and Chen, W. A multi-power law for loss curve prediction across learning rate schedules. ICLR 2025. arXiv:2503.12811.
- Tissue, H., Wang, V. and Wang, L. Scaling law with learning rate annealing. arXiv:2408.11029, 2024.
- Wu, Y., Ren, M., Liao, R. and Grosse, R. Understanding short-horizon bias in stochastic meta-optimization. ICLR 2018. arXiv:1803.02021.
- Xiong, Y., Chen, X., Ye, X., et al. Temporal scaling law for large language models. arXiv:2404.17785, 2024.
