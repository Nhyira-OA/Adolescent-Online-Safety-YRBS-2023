# Beyond the Average

**Assessing the robustness of social media and electronic bullying associations**  
David Obeng-Asamoa | December 2026

Exploratory secondary analysis of the 2023 US National Youth Risk Behavior Survey (YRBS). Not peer reviewed.

[Read the one-page research brief (PDF)](YRBS_Research_Brief.pdf)

## Research question
How sensitive is the association between frequent social media use and electronic bullying to demographic sample restrictions, influential sampling clusters and model specification?

## Results
Survey-weighted modified Poisson models adjusted for sex, grade and race/ethnicity. The third model additionally adjusts for grouped sexual identity.

| Model | N | Adjusted PR (95% CI) |
|---|---:|---|
| Full analytical sample | 14,753 | 1.03 (0.55–1.95) |
| Valid identity responses | 13,123 | 1.52 (1.24–1.87) |
| Additional identity adjustment | 13,123 | 1.55 (1.26–1.90) |
| Exclude influential cluster | 14,629 | 1.55 (1.27–1.89) |

![Prevalence ratio sensitivity](figures/01_prevalence_ratios.png)

The logistic models show a similar pattern; the identity interaction p-value is 0.808. The full sample estimate is imprecise, not evidence of no association. Cluster exclusion is diagnostic only.

## Methods and limitations
20,103 records, 16 strata, 89 PSUs; fixed 73 design degrees of freedom for comparability. Frequent use is several times daily or more; electronic bullying is reported for the preceding 12 months. Sex codes 1–2, grade 1–4 and race codes 1–8 are retained; race codes 6 and 7 are combined. Identity code 1 is heterosexual; codes 2–5 are grouped, including questioning; code 6 and missing responses are excluded only in identity-restricted models. Complete-case analysis is used. Missingness mechanisms are uncertain. The influential cluster is retained in the primary model. Cross-sectional self-report data cannot establish causality or generalise directly to Ghana. This is not an exact CDC replication (grade rather than age, among other differences). The probability figure uses Python conditional delta-method intervals and has not been separately validated in R. Cluster diagnostics are exploratory.

## Reproduce
See [data instructions](data/README.md). From the repository root, install Python dependencies with `pip install -r requirements.txt`, then run `python scripts/yrbs_analysis.py`, `python scripts/yrbs_diagnostics.py`, `python scripts/yrbs_cluster_detail.py` and `python scripts/generate_figures.py`. For R, install `survey` and run `Rscript scripts/validate.R`. The R script is a consolidated reconstruction of the commands run in Posit Cloud; this packaged version has not been executed in R. Original exported R results are preserved in `results/`. Figure 2 generation uses saved Python estimates, not a fresh probability fit; the analysis script prints those estimates independently. Python scripts use the raw implied-decimal weights in some fits; a constant scaling cancels in the estimates and custom sandwich calculation. Do not interpret default model-based standard errors from those fits.

## Transparency
AI assisted code development, statistical analysis, interpretation, drafting and packaging. The applicant ran R validation in Posit Cloud and supplied outputs. Author review and verification of all claims are required before public release. No peer review or institutional endorsement is claimed. See [references](references.md).
