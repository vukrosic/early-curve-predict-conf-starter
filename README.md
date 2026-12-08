<!-- starter-top:start -->
# Early Loss Picks Too-High Learning Rates Under Flat Schedules, Not Decaying Ones

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1.png)

**Question:** How well does a fit to the first 20% of a loss curve predict the final loss, and for which schedules and lengths?

**Result:** Picking the learning rate by the loss at 20% of the run works under cosine and linear decay but picks a rate 2-4x too high under a constant rate and under WSD, because the same rate leads early under every schedule while the best final rate differs; for the final value, scaling the current loss by finished runs beats curve fits.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/early-curve-predict-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/early-curve-predict-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/early-curve-predict-conf-starter
cd early-curve-predict-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each question can start today on a laptop. Runs use the testbed with `--diag 1`, which stores 32 chunk means of the training loss in the row; `analysis/predict.py` then scores every predictor on the new rows.

**Is the flat-schedule bias still there on a fine rate grid?** The new sweeps space rates 2x apart, so "too high" is one or two grid steps. Run 8 rates spaced 1.25x apart around the best (0.004-0.02) at width 32 and 64, constant and WSD, 200 steps:
   `python3 testbed/train.py --data data/fineweb_v1024 --d 32 --layers 2 --heads 1 --qk_norm 1 --seq 128 --batch 8 --eval_tokens 65536 --steps 200 --sched const --lr 0.008 --diag 1 --tag q1_const_lr0.008`
   Pass bar: the 20% leader is above the best rate in at least 3 of 4 constant-schedule sweeps, and its regret stays above 0.01.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Early Loss Picks Too-High Learning Rates Under Flat Schedules, Not Decaying Ones".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
At 20% of a run, the rate with the lowest loss is the right learning rate under cosine and linear decay (mean regret 0.002 and 0.005) but too high under a constant rate (10 of 11 sweeps, regret 0.033) and under WSD (9 of 11, gone by mid-run); a power-law fit helps the flat schedules and hurts the decaying ones, and for the final loss value the current loss times the ratio from finished runs of another width has the lowest error (0.082 against 0.236 for a power law). Paper: PAPER.pdf (source PAPER.md).

| Path | What it is |
|---|---|
| testbed/ | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices, Adam on embeddings, head and norms; constant, cosine and WSD schedules (WSD with decay share 1 is linear decay); with the diag flag each run stores 32 chunk means of its training loss. |
| data/ | FineWeb-Edu token files, 1,024-token BPE (built by testbed/prepare_data). |
| runs/curves | 3,512 reused training-loss curves (cosine schedule, widths 16-512, 75-2,000 steps, 36.9k-7.4M parameters) gathered from the other small-scale starters' run rows by analysis/collect_curves. |
| runs/new | 208 new runs: 4 schedules (constant, WSD with 20% decay, linear decay, cosine) x widths 16-64 (41k-238k parameters) x 100-200 steps (plus 400 at width 32) x 4-6 learning rates 2x apart; 11 rate sweeps per schedule. |
| runs/predictions, runs/summary, runs/summary_new, runs/leaders | Every predictor's guess per run and prefix share (10-80%); error and ranking scores for the reused and the new runs; the leading and the best rate of each new sweep. |
| analysis/ | collect_curves (gather curves), predict (fit the predictors), summarize (scores), leaders (leading vs best rate), figures, make_grid, run_grid and check_repro. |
| baselines/README.md | The 5 published predictors and their scores on the reused curves. |
| direction/ | DIRECTION.md, IDEAS.md (open questions with commands), LITERATURE.md (closest papers). |
| reproduce.sh | Reruns 12 of the new 100-step runs (about 5 s each on one CPU core) and checks each final loss against the grid file. |

To use it: install requirements-train.txt, run reproduce.sh, then run collect_curves, predict, summarize (once with the reused flag, once with the new flag), leaders and figures in analysis/ in that order; paper/build_pdf turns PAPER.md into PAPER.pdf.

Small scale: 36.9k-7.4M parameters, 75-2,000-step runs, training-loss curves of 32 points, CPU only, one learning rate shared by the Muon and Adam parts, no GPU check.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
