# Open questions

Each question can start today on a laptop. Runs use the testbed with `--diag 1`, which stores 32 chunk means of the training loss in the row; `analysis/predict.py` then scores every predictor on the new rows.

1. **Is the flat-schedule bias still there on a fine rate grid?** The new sweeps space rates 2x apart, so "too high" is one or two grid steps. Run 8 rates spaced 1.25x apart around the best (0.004-0.02) at width 32 and 64, constant and WSD, 200 steps:
   `python3 testbed/train.py --data data/fineweb_v1024 --d 32 --layers 2 --heads 1 --qk_norm 1 --seq 128 --batch 8 --eval_tokens 65536 --steps 200 --sched const --lr 0.008 --diag 1 --tag q1_const_lr0.008`
   Pass bar: the 20% leader is above the best rate in at least 3 of 4 constant-schedule sweeps, and its regret stays above 0.01.

2. **Does the reference ratio transfer across widths 4x apart?** Restrict the reference runs to width 16 and predict width 64. Pass bar: median error at 20% stays under 0.2.

3. **Can a learning-rate-aware ratio fix the WSD case?** Before the decay starts, every WSD run looks like a constant run. Fit the final drop (loss before decay minus final loss) against the peak rate on reference runs, then add it to the current loss. Pass bar: WSD Spearman at 20% above 0.8.

4. **Where does the 10% prefix break?** At 10% a 100-step run has 3 trace points, so the 3-parameter power law is exactly fitted. Log the training loss every step instead of 32 chunk means (a small change where the trace is built in the training script) and see whether the 10% error falls. Pass bar: 10% error at most the 20% error of the 32-point trace.

5. **Loss spikes in the prefix.** 27% of the reused runs rise more than 0.3 above their running minimum. Drop prefix points after a spike, or fit on the running minimum, and rescore. Pass bar: error on spiky runs within 1.5x of smooth runs.

6. **Validation curves instead of training curves.** Rerun 50 configurations with `--curve_points 32` (validation loss at 32 steps) and compare the errors. Pass bar: the method order (ratio best for value, current loss best for ranking) stays the same.

7. **Multi-power law (Luo et al. 2025) from a prefix.** Fit its decay term on reference runs and only the power-law part on the prefix, like the Tissue variant here. Pass bar: beats the reference ratio on WSD at 20%.

8. **Larger models.** Repeat the new grid at 1-20M parameters (width 256-512, 4 layers) on a GPU. Pass bar: the method order holds.
