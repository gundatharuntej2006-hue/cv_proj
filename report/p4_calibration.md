# Probability Calibration & Temperature Scaling (Section 8, Table 12.2)

**Author:** Person 4 (`@tb-p4`)  
**Artifacts:** `artifacts/p4/calibration/`, `artifacts/p4/tables/t12_2_calibration.csv`

---

## 1. Motivation and Protocol
Temperature scaling adjusts the classifier probabilities used for triage. The conformal risk bound depends on exchangeability with the calibration cohort.

Per pre-registered governance rule **H6** and Decision **D22**, Platt Temperature Scaling is fitted **exclusively on the development split** after freezing classifier heads (D08–D11) and the kNN OOD gate (D13). The calibration split is never used for temperature fitting.

## 2. Formulation
For raw logit $z \in \mathbb{R}$, calibrated probability is computed via:
$$p_{\text{cal}} = \sigma\left(\frac{z}{T}\right) = \frac{1}{1 + \exp(-z / T)}$$

Optimal temperature $T^*$ is obtained by minimizing negative log-likelihood (NLL) on the development cohort:
$$T^* = \arg\min_{T > 0} -\frac{1}{N_{\text{dev}}} \sum_{i=1}^{N_{\text{dev}}} \left[ y_i \log \sigma\left(\frac{z_i}{T}\right) + (1 - y_i) \log \left(1 - \sigma\left(\frac{z_i}{T}\right)\right) \right]$$

## 3. Development fit

D22 locks **T = 0.8231** for the weighted-sampler head `radino_regional_g12_max_bin` (head SHA-256 prefix `2a9fe30b`). The fit used 642 C01 v1 development images (60 TB and 582 non-TB). Development NLL was 0.2289 before scaling and 0.2236 after scaling. Development ECE over 10 equal-width bins was 0.1014 before scaling and 0.0847 after scaling. [D22 decision](../decisions/p4_temperature.json) · [Development fit](../artifacts/p4/calibration/dev_temperature_fit.json)

## 4. Sealed internal-test calibration (Table 12.2)

Eligible TB and non-TB counts are **TBD** pending the frozen exclusions and sealed run.

| Metric | Point estimate | 95% bootstrap CI |
|---|---|---|
| Uncalibrated ECE | TBD | TBD |
| Calibrated ECE (T = 0.8231) | TBD | TBD |
