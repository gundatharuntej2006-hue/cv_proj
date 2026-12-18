# Limitations, Scope Honesty & Governance Audit (Section 21)

**Author:** Person 4 (`@tb-p4`)  
**Scope:** Honest clinical limitations, known technical caveats, and no-test-tuning gate audit.

---

## 1. Scope and clinical boundaries

- **Decision support.** The system prioritizes cases for community screening triage. Prospective clinical validation is pending.
- **Retrospective data.** The measured P4 results come from TBX11K development. Shenzhen and Montgomery are planned exploratory evaluations because of prior P2 exposure.
- **Microbiological confirmation.** A radiograph flagged during triage requires confirmatory testing through the clinical pathway.

## 2. Technical limitations

- **Latent TB lesions.** The small latent-TB sample limits what can be concluded about lesion detection in that subgroup.
- **External calibration transfer.** The conformal false-negative bound assumes exchangeability with calibration. External coverage and the need for local recalibration are TBD.
- **Detector overproduction.** At the locked D18 cutoff of 0.011, three of six public non-TBX11K images produced 45, 172 and 97 boxes. The planned D04 analysis will quantify box counts and detector-triggered referrals. [D18 decision](../decisions/p3_det_conf_threshold.json)
- **Detector contingency.** If development AP50 falls below 0.05, the registered D16 contingency disables the link rule and records the negative finding. [D16 decision](../decisions/p3_det_input_size.json)

## 3. Governance audit

- The sealed gate requires locked decisions D01 through D24. D23 is pending review and lock. Sealed internal-test results and the challenge outcome are TBD.
- The exposure reconciliation carries forward prior model exposure and P4's whole-split declaration that image- or case-level access cannot be ruled out for either sealed split. Frozen exclusions and final eligible denominators are TBD. [P4 declaration](../docs/p4_coordination_2026-12-03.md#p4-personal-exposure-declaration-2026-12-11)
