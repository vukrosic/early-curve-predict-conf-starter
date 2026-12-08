# Closest published work

Verdict: PARTLY KNOWN.

Closest paper: Xiong et al. 2024 (arXiv 2404.17785, "Temporal Scaling Law for Large Language Models"): fits how test loss falls over steps and predicts later losses from an early training period, for hyperparameter choice on the target model.

Also close:
- Tissue et al. 2024 (arXiv 2408.11029, "Scaling Law with Learning Rate Annealing"): L(s) = L0 + A S1^-alpha - C S2, with S1 the learning-rate area and S2 the annealing area; fits full curves and predicts other schedules.
- Luo et al. 2025 (arXiv 2503.12811): multi-power law for loss curves across schedules (full-curve fits).
- Bergsma et al. 2025 (arXiv 2509.25087, "Scaling with Collapse"): extrapolates final loss from partial runs; for early stopping the current loss works very early, the extrapolation later.
- Domhan et al. 2015 (IJCAI) and Adriaensen et al. 2023 (arXiv 2310.20447): learning-curve extrapolation for hyperparameter search; Kadra et al. 2023 (arXiv 2302.00441) power-law curves for ranking configurations; Li et al. 2017 (Hyperband, arXiv 1603.06560) ranks by the current loss.

Gap this starter takes: none of these compares the plain current loss against curve fits for ranking learning-rate and width settings, split by schedule (constant, cosine, WSD, linear decay) and by prefix share (10, 20, 40%), at small scale under Muon, on thousands of finished curves. The claim is limited to that comparison and to where each predictor breaks (loss spikes, schedules whose decay starts after the prefix).
