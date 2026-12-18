# Conformal 3-Way Triage & Detector Link Rule (Section 9, Table 12.3)

**Author:** Person 4 (`@tb-p4`)  
**Artifacts:** `artifacts/p4/triage/`, `artifacts/p4/tables/t12_3_triage.csv`

---

## 1. Conformal Risk Control Lower Threshold (Section 9.1)
The lower threshold uses split conformal risk control on the labelled TB cases in the calibration split.

With target significance level $\alpha = 0.10$, the conformal lower threshold $t_{\text{lower}}$ is determined by:
$$k = \lfloor (n + 1) \alpha \rfloor$$
The lower threshold uses the $k$-th smallest calibrated TB score.

The threshold is defined only when $k \ge 1$. At $\alpha=0.10$, this requires at least **nine labelled TB calibration cases**. Smaller local subsets must be reported as insufficient for conformal risk control rather than assigned a threshold. This bound assumes the calibration and future TB cases are exchangeable.

## 2. Precision-Constrained Upper Threshold (Section 9.2)
To reserve the `TB` confident category for actionable suspect cases, $t_{\text{upper}}$ is selected as the lowest threshold $\ge t_{\text{lower}}$ achieving precision $\ge 80\%$ on calibration with at least 10 predicted TB cases supporting that threshold. If unattainable, $t_{\text{upper}} = 1.01$, routing all screen-positive cases to `REFER`.

D23 locks the lower threshold at **0.1929** and the upper threshold at **0.7996**. On C01 v1 calibration (869 cases, including 97 TB cases), classifier-only sensitivity at the lower threshold was **91.75%** (89/97). Precision at the upper threshold was **80%** (64/80). The detector link rule was disabled for this calibration fit. [D23 decision](../decisions/p4_triage_thresholds.json)

## 3. Detector Link Rule (Section 9.3)
For a case with $p < t_{\text{lower}}$ (pre-link `NOT_TB`), at least one D-FINE box with confidence **≥ 0.011** changes the final category to `REFER`. D18 locks the box confidence cutoff. [D18 decision](../decisions/p3_det_conf_threshold.json)

## 4. Sealed internal-test triage (Table 12.3)

| Metric | Without link rule (95% Wilson CI) | With link rule (95% Wilson CI) |
|---|---|---|
| Screen-positive sensitivity | TBD | TBD |
| Screen-positive specificity | TBD | TBD |
| Referral rate | TBD | TBD |
| TB-category precision | TBD | TBD |
