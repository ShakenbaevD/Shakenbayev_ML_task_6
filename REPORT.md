# Task 6 report

Student ID: S24073246
Variant: 2

## Part A — Who will leave?

1. Used: city, plan, contract, age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m, outages_90d.
   Excluded customer_id (identifier); days_since_last_login (measured at the later export date in training, causing future-information leakage); churned is the target, never a predictor.
2. Selected random_forest by mean precision@10% in 3-fold stratified CV on the 80% development set (0.5417); all preprocessing was fitted inside each fold.
   Untouched 20% holdout: precision@10% = 0.5167 (62/120 in the top 10% of 1200 rows). Split/CV seed: 24073246; holdout was evaluated only after model selection.
3. Limit: this random-split estimate cannot measure future changes in customer behaviour between the June training snapshot and September scoring snapshot.

## Part B — Customer types, and records to check

1. What I did to the columns before clustering, and why:
2. How I chose the number of groups, and one line per group:
3. How I decided which records are suspicious:

## Part C — Support messages

1. My estimate of macro-F1, and how I got it:
2. The words my model relies on most for each topic, and what that told me:
