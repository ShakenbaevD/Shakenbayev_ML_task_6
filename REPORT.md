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

1. Used monthly_spend_tg, data_gb, voice_min, roaming_days and topups_per_month; StandardScaler put them on comparable scales. Excluded customer_id (output key) and account_number (billing identifier, not behaviour).
2. Chose 4 groups by the highest silhouette (0.5457) among KMeans solutions with k=2..8, 30 initialisations each, seed 24073246.
   Segment 0 (n=300): low usage and low spend; medians 2976 KZT, 4.1 GB, 126 min, 0 roaming days, 2 top-ups.
   Segment 1 (n=610): voice-heavy customers; medians 8202 KZT, 8.2 GB, 893 min, 1 roaming days, 5 top-ups.
   Segment 2 (n=387): frequent roaming; medians 8642 KZT, 19.6 GB, 359 min, 9 roaming days, 6 top-ups.
   Segment 3 (n=703): data-heavy customers; medians 8676 KZT, 40.7 GB, 153 min, 1 roaming days, 4 top-ups.
3. Ranked the minimum robust Mahalanobis distance to any group (MinCovDet, support_fraction=0.85); selected exactly 40 largest distances. This detects inconsistent combinations without treating a whole valid customer type as anomalous.

## Part C — Support messages

1. Removed helpdesk Ref/desk lines and greetings; used word_logistic with TF-IDF features. message_id is an output key, not a predictor.
   Identical cleaned texts were grouped: 3-fold stratified group CV on 1288 development rows selected the model (macro-F1 0.8296); untouched holdout of 312 rows gave macro-F1 0.8114, with zero shared text groups; seed 24073246.
2. Highest positive word coefficients for account: to, my, mistake, registered, number, profile.
   Highest positive word coefficients for billing: payment, was, month, not, fee, refund.
   Highest positive word coefficients for device: router, sim, modem, phone, set, of.
   Highest positive word coefficients for network: keeps, dropping, signal, reach, website, down.
   Topic words capture access, charges, equipment and connectivity; high-ranked function words (to, my, was, of) also show dependence on phrasing templates. Ref/desk codes were removed; generic or multi-topic requests remain difficult.
