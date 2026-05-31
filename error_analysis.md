# Error Analysis – LightGBM Churn Model

## Introduction

In a binary churn classification task two types of errors occur:

- **False Positives (FP):** The model predicted a customer would churn within 60 days, but they did not.
  *Business impact:* Wasted campaign spend — win-back offers sent to customers who were not actually at risk.

- **False Negatives (FN):** The model predicted a customer would NOT churn, but they did.
  *Business impact:* Missed at-risk customers — no intervention was triggered, leading to lost revenue.

All examples below are drawn from the **test set** using the chosen prediction threshold of **0.4**.
Test set size: 336 rows | Churn rate: 50.0%
Total FPs on test set: 49 | Total FNs on test set: 21

---

## False Positive Examples (Predicted Churn = 1, Actual = 0)

These customers looked risky to the model but did not churn.

| customer_id | Pred Prob | Recency | Freq 180d | Monetary | Sessions 30d | Last Visit | Tickets | Loyalty Tier | Segment |
|---|---|---|---|---|---|---|---|---|---|
| CUST01614 | 0.924 | 103 | 2 | 1352 | 4 | 4 | 0 | Not Enrolled | At-Risk |
| CUST01017 | 0.912 | 133 | 2 | 1167 | 3 | 13 | 0 | Not Enrolled | At-Risk |
| CUST01246 | 0.909 | 262 | 0 | 0 | 1 | 60 | 0 | Silver | Dormant |
| CUST01370 | 0.897 | 161 | 2 | 1246 | 2 | 35 | 0 | Not Enrolled | At-Risk |
| CUST02171 | 0.883 | 120 | 1 | 1067 | 1 | 11 | 0 | Not Enrolled | Others |

**Interpretation:**
- FP customers tend to have high recency (days since last purchase ≈ 156) and low sessions (2.2/month), which mimic early churn signals.
- Despite these warning signs they were retained — possibly by organic re-engagement or seasonality.
- Many appear in the *Dormant* or *At-Risk* segments, reinforcing the model's suspicion, yet they returned without intervention.
- Loyalty tier status (Silver/Not Enrolled) means the model sees no strong retention anchor, adding to the false alarm.

---

## False Negative Examples (Predicted Churn = 0, Actual = 1)

These customers churned but the model missed them.

| customer_id | Pred Prob | Recency | Freq 180d | Monetary | Sessions 30d | Last Visit | Tickets | Loyalty Tier | Segment |
|---|---|---|---|---|---|---|---|---|---|
| CUST00184 | 0.068 | 14 | 3 | 2457 | 6 | 6 | 0 | Platinum | Champions |
| CUST01655 | 0.071 | 13 | 2 | 1359 | 2 | 7 | 0 | Not Enrolled | Loyal Customers |
| CUST00866 | 0.107 | 26 | 1 | 1281 | 5 | 1 | 0 | Not Enrolled | Others |
| CUST01990 | 0.134 | 59 | 4 | 3878 | 11 | 7 | 0 | Silver | Loyal Customers |
| CUST00592 | 0.135 | 20 | 1 | 627 | 3 | 1 | 0 | Not Enrolled | Discount-Sensitive |

**Interpretation:**
- FN customers show misleadingly healthy surface signals: moderate recency (26 days), decent frequency (2.2 orders), and reasonable session counts (5.4/month).
- The model interprets these as signs of engagement, but churn can be driven by unobserved factors — competitor offers, life events, or quality decline — that are absent from the feature set.
- Several FN customers hold Silver/Gold loyalty tiers, so the model assigns them a lower churn probability, masking silent disengagement.

---

## Patterns Observed in Errors

| Pattern | False Positives | False Negatives |
|---|---|---|
| Recency signal | High recency (long gap) triggers FPs | Moderate recency hides FNs |
| Web engagement | Low sessions but FP customers still return | FN customers appear active until they stop abruptly |
| Loyalty tier | Not Enrolled / Silver inflates risk score | Silver/Gold suppresses risk score |
| Ticket activity | High ticket count → model flags as risky (FP) | Low ticket count → model assumes satisfaction (FN) |
| Segment | Dormant / At-Risk segments over-flagged | Champions / Loyal over-trusted |

---

## Recommendations

1. **Add temporal features:** Month-over-month change in sessions and purchase frequency would catch sudden drop-offs that fool the current model (reduces FNs among "stable" customers who suddenly quit).

2. **Introduce post-purchase satisfaction signal:** Net Promoter Score or explicit product review sentiment would surface the hidden dissatisfaction that causes FNs among high-loyalty customers.

3. **Cost-sensitive threshold tuning by segment:** For Loyal Customers and Champions, lower the FN cost weight and raise the threshold to reduce FPs. For At-Risk and Dormant, keep or lower the threshold to maximise recall.

4. **Decay features:** A "last 30d vs prior 30d" ratio for sessions, orders, and spend would capture declining trajectories not visible in absolute values (helps resolve both FPs and FNs).

5. **Re-evaluate Dormant FPs:** Many FP customers belong to the Dormant segment but returned organically. Consider a separate micro-model or rule-based filter for this segment to avoid over-sending win-back campaigns.
