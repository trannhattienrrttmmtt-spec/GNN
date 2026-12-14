# Stability report — RF AF + GAT AF Late Fusion

## Validation summary

- Fusion Validation F1 mean±std 0.9761±0.0010; PR-AUC 0.9914±0.0008. RF-GAT probability Pearson 0.8075±0.0098; Spearman 0.5796±0.0107.
- Alpha/threshold per seed: 42: α=0.30, t=0.44; 100: α=0.20, t=0.44; 777: α=0.30, t=0.42; 999: α=0.05, t=0.38; 2024: α=0.30, t=0.44

## Test stability summary

- Fusion Test F1 mean±std 0.7964±0.0227; PR-AUC 0.7905±0.0010. Fixed RF Test F1 0.7877, PR-AUC 0.7909.
- F1 higher than RF: 4/5; lower: 1/5. Paired ΔF1 mean±std +0.0087±0.0227.
- Fusion FP/FN transitions across seeds (Test): 31.0 RF-correct→Fusion-wrong cases mean per seed; 50.2 RF-wrong→Fusion-correct cases mean per seed.

## Conclusions

Observed: GAT sometimes corrects RF errors on Validation, but probability scores are strongly correlated; selected validation gains are small. The fusion F1 advantage is seed-sensitive: seed 999 is the sole Test regression, with a precision/false-positive penalty.
Possible but unconfirmed explanation: time distribution and probability calibration shift between steps 31–34 and Test steps 35–49. These observations do not establish that alpha or threshold alone caused the regression.
Recommendation: keep RF as the established baseline and describe RF+GAT as an exploratory late-fusion method, not the confirmed main method. A new independent temporal holdout or a pre-registered future-period study is needed for confirmation.

All Test results are exploratory/post-hoc. The five GAT seeds share one Test split and one fixed RF; do not treat them as five independent Test datasets or run statistical significance tests on that assumption.
