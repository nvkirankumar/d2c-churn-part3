# Model Card – D2C Customer Churn Predictor

## 1. Model Details

| Attribute | Value |
|---|---|
| **Model name** | D2C Customer Churn Predictor v1.0 |
| **Algorithm** | LightGBM (Gradient Boosted Decision Trees) |
| **Baseline** | Logistic Regression with StandardScaler |
| **Training date** | 2026-05-20 |
| **Version** | 1.0 |
| **Framework** | lightgbm 4.x, scikit-learn, Python 3.10+ |
| **Artifact** | part3/model.pkl (joblib serialised bundle) |
| **Prediction type** | Binary classification (churn within 60 days) |
| **Chosen threshold** | 0.4 (favour recall over precision) |

**Key hyperparameters (LightGBM):**
- n_estimators: 500 (with early stopping on validation log-loss)
- learning_rate: 0.05
- num_leaves: 31
- min_child_samples: 20
- class_weight: balanced

---

## 2. Intended Use

### Primary use cases
- **Proactive churn intervention:** Score the active customer base weekly or monthly and route high-risk customers to win-back or retention campaigns.
- **Marketing budget prioritisation:** Rank customers by churn probability to maximise ROI on outreach spend.
- **Segment-level monitoring:** Track aggregate churn risk scores per RFM segment over time as a business health indicator.

### Out-of-scope uses
- **New customers (< 30 days since signup):** The model relies on 180-day order history and 30-day web signals that do not exist yet. Predictions for new customers will be unreliable.
- **Real-time individual decisions:** The model is calibrated for batch scoring; it should not gate individual purchase flows in real time.
- **Cross-brand or multi-merchant generalisation:** Trained exclusively on this D2C brand's behavioural data; it should not be applied to other brands without retraining.
- **Legal / credit decisions:** Churn probability is a marketing signal and must not be used for credit scoring or any decision with legal consequence.

---

## 3. Training Data

| Attribute | Details |
|---|---|
| **Source file** | data/rfm_modeling_snapshot.csv |
| **Segment labels** | part2/segments.csv (RFM-derived) |
| **Snapshot date** | Fixed point-in-time snapshot (prevents leakage) |
| **Training rows** | 1,728 customers |
| **Train churn rate** | 47.0% |
| **Feature types** | RFM scores, order signals, support tickets, web/app engagement, demographic attributes, RFM segment |
| **Time window** | 180-day order history + 90-day support history + 30-day web activity |
| **Target** | Binary: did customer churn in the next 60 days after snapshot? |

**Preprocessing applied:**
- `avg_rating_180d` nulls filled with column median (4.00)
- `loyalty_tier` NaN and "None" → "Not Enrolled"
- Categorical features: OrdinalEncoder (LightGBM handles ordinally-encoded categoricals natively)
- Logistic Regression features: additional StandardScaler applied

---

## 4. Evaluation Data

| Split | Rows | Churn Rate |
|---|---|---|
| Validation | 336 | 43.8% |
| Test | 336 | 50.0% |

Splits are pre-defined in the `split` column of the snapshot file (not random at evaluation time) to ensure reproducibility.

---

## 5. Performance Metrics

### At Default Threshold (0.5)

| Model | Split | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | Val  | 0.8125 | 0.8 | 0.7619 | 0.7805 | 0.8844 | 0.8692 |
| Logistic Regression | Test | 0.8155 | 0.8118 | 0.8214 | 0.8166 | 0.8868 | 0.8802 |
| LightGBM | Val  | 0.8006 | 0.7703 | 0.7755 | 0.7729 | 0.8757 | 0.8584 |
| LightGBM | Test | 0.7976 | 0.7874 | 0.8155 | 0.8012 | 0.8679 | 0.8405 |

### At Chosen Threshold (0.4) — Business-Optimised

| Model | Split | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| LightGBM | Val  | 0.8036 | 0.7455 | 0.8367 | 0.7885 | 0.8757 | 0.8584 |
| LightGBM | Test | 0.7917 | 0.75 | 0.875 | 0.8077 | 0.8679 | 0.8405 |

**Threshold justification:** A threshold of 0.4 (below the default 0.5) prioritises recall, ensuring the model catches a greater share of true churners. In a churn-prevention context, the cost of a missed churner (lost customer lifetime value) typically exceeds the cost of a false positive (one unnecessary retention offer). At threshold=0.4 the model achieves recall=0.875 on test, compared to 0.8155 at threshold=0.5, while keeping precision at 0.75.

---

## 6. Limitations

| Limitation | Description |
|---|---|
| **New customers** | Customers with < 30 days since signup have sparse or zero web and order signals. The model was not trained specifically for this cohort and will under-predict churn for them. |
| **No support tickets** | ~40% of customers have zero support tickets. For these customers, support-based features carry no signal, and the model relies entirely on RFM and web features. |
| **Static snapshot** | The model is a point-in-time snapshot model. It does not account for very recent events (last 24–48 hours). Real-time triggers should supplement batch predictions. |
| **Loyalty tier sparsity** | 58% of customers have no loyalty tier (Not Enrolled). The model cannot leverage tier-based retention signals for the majority of the base. |
| **Category drift** | If the product catalogue or preferred_category distribution shifts significantly, category-based features may degrade in predictive power. |
| **No causal inference** | The model identifies correlation, not causation. Sending a campaign based on a high churn score does not guarantee that the campaign caused retention. |

---

## 7. Ethical Risks

| Risk | Description | Mitigation |
|---|---|---|
| **Age group fairness** | Customers in older age brackets may have different digital behaviour patterns. If the model disproportionately flags one age group, younger/older customers may receive more or fewer offers. | Monitor churn score distributions and intervention rates broken down by age_group quarterly. |
| **City tier bias** | Tier-1 city customers may have richer feature history (more orders, more sessions) leading to systematically lower predicted churn. Tier-3 city customers may be under-served by retention campaigns. | Report precision/recall separately per city_tier; consider stratified threshold tuning. |
| **Acquisition channel disparities** | Customers acquired via paid channels may show different lifetime value patterns. Systematic under-scoring of organic customers could misallocate retention budgets. | Track false negative rates per acquisition_channel. |
| **Marketing consent** | The feature marketing_consent is used as a predictor but should also gate whether a customer receives a campaign. Ensure predictions are never acted upon for customers with consent=False. | Enforce a hard downstream filter: do not send retention campaigns to marketing_consent=False customers regardless of churn score. |
| **Retention campaign equity** | High-frequency win-back campaigns may constitute a form of price discrimination if targeted primarily at high-spend segments. | Cap campaign frequency per customer; ensure all-segment coverage with proportionate budgets. |

---

## 8. Monitoring Needs

| Monitor | Frequency | Trigger for Retraining |
|---|---|---|
| **Prediction score distribution** | Weekly | Mean predicted churn probability shifts > 5 percentage points from baseline |
| **Feature distribution drift** | Monthly | PSI (Population Stability Index) > 0.2 for top-5 features |
| **Actual churn rate vs predicted** | Monthly | Calibration error (Brier score) increases > 15% relative to baseline |
| **Model ROC-AUC on labelled holdout** | Quarterly | AUC drops below 0.70 |
| **Segment-level churn rates** | Monthly | Any segment's actual churn rate deviates > 10 pp from model expectation |
| **Retraining cadence** | Quarterly (minimum) | Always retrain when any trigger above fires, or after major product/pricing change |

**Recommended retraining data window:** Rolling 12 months of order history to capture seasonal patterns.

---

*Model card prepared: 2026-05-20 | Project: D2C Customer Churn Capstone Part 3*
