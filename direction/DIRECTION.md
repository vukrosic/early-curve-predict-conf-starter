# Research direction

- Question (one sentence): How well does a fit to the first 20% of a loss curve predict the final loss, and for which schedules and lengths?
- One-sentence result: Picking the learning rate by the loss at 20% of the run works under cosine and linear decay but picks a rate 2-4x too high under a constant rate and under WSD, because the same rate leads early under every schedule while the best final rate differs; for the final value, scaling the current loss by finished runs beats curve fits.
- Findings (numbers, runs, how they were checked):
  1. Under cosine and linear decay the 20% leader is the best rate or one step above: mean regret 0.002 and 0.005 over 11 sweeps each; on 107 reused cosine sweeps the current loss reaches Spearman 0.94 and median regret 0.021, against 0.77 and 0.038 for a power law (runs/summary.json, runs/summary_new.json).
  2. Under a constant rate the 20% leader is too high in 10 of 11 sweeps (6 by 2x, 4 by 4x; all 7 interior sweeps), still 3 of 11 at 80% of the run; under WSD 9 of 11 at 20% and 0 at 50%. The leader is the same rate under all four schedules in 31 of 33 paired sweeps; the best final rate under cosine and linear decay is a median 2x the constant one (runs/leaders.json).
  3. A power-law fit lowers regret under constant and WSD (0.033 to 0.019, 0.022 to 0.009) and raises it under cosine and linear decay (0.002 to 0.012, 0.005 to 0.014).
  4. Value error at 20%: reference ratio 0.082 (new) and 0.175 (reused); power law 0.236 and 0.286; Tissue form with reference annealing 0.176 and 0.230; Tissue form fitted on the prefix alone breaks (0.89 and 35).
- Who it is for (one sentence): anyone who stops runs early to pick a learning rate, or who wants a final-loss estimate from a partial run.
- What is not shown yet: a GPU check, sizes above 7.4M parameters, other data, validation-loss curves, finer rate grids under constant and WSD schedules, a predictor that uses the rate itself to correct the flat-schedule bias (open question 3), and a run with Adam on every layer.
