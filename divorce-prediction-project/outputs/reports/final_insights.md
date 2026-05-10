# Final Insights

## Modeling conclusion

The recommended screening model is **AdaBoost** using the **domain_engineered** feature set.
It was selected from the high-recall policy group using validation F2-score, because F2 gives more weight to recall than precision.

- Threshold: 0.3114
- Test recall: 0.894
- Test precision: 0.416
- Test F1-score: 0.568
- Test F2-score: 0.727
- False negatives: 42
- False positives: 500

This means the model is suitable for early-risk screening, not for automatic decisions. It catches most positive cases but produces many false positives.

## Most influential input factors

Permutation importance with F2-score points to these key variables:

- trust_score
- infidelity_occurred
- financial_stress_level
- communication_score
- domestic_violence_history
- marriage_duration_years
- employment_status
- num_children

Model feature importance after domain feature engineering points to:

- duration_age_ratio
- relationship_risk_score
- infidelity_occurred
- combined_income
- relationship_quality_score
- trust_score
- marriage_duration_years
- communication_score

## Clustering insight

K-Means cluster **1** has the highest observed divorce rate, but the gap between clusters is modest.
This means clustering is useful for segmentation, while classification and association rules provide stronger risk signals.
Its profile is:

- Divorce rate: 41.6%
- Sample count: 2017
- Financial stress: 7.02
- Conflict frequency: 1.97
- Trust score: 6.22
- Communication score: 6.16
- Social support: 6.01

## Association-rule insight

The strongest high-risk rules also emphasize low trust, low communication, infidelity, financial stress, and mental-health indicators:

- Infidelity, Low_Trust -> Divorced (confidence=0.538, lift=1.351)
- Infidelity, Low_Communication -> Divorced (confidence=0.522, lift=1.312)
- Low_Communication, Low_Trust, employment_status_Full-time -> Divorced (confidence=0.521, lift=1.309)
- Low_Communication, Low_Trust, conflict_resolution_style_Collaborative -> Divorced (confidence=0.520, lift=1.307)
- High_Financial_Stress, Low_Trust, employment_status_Full-time -> Divorced (confidence=0.510, lift=1.281)

Risk item prevalence in the transaction table:

- High_Financial_Stress: 35.3%
- Low_Communication: 30.4%
- Low_Trust: 30.1%
- Mental_Health_Issue: 20.4%
- Infidelity: 14.9%

## Overall interpretation

Across the model, clustering, and association rules, the recurring risk pattern is not a single variable. The consistent signal is a combination of:

- weakened trust,
- weak communication,
- high financial stress,
- infidelity or other serious relationship events,
- mental-health pressure,
- conflict patterns.

The final recommendation is to position the project as a decision-support and screening analysis, with recall prioritized to reduce missed high-risk cases.
