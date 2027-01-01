-- FraudGraph AI - Point-in-Time Account Behavioral & Structural SQL Feature Extraction
-- Strictly uses transactions with day_index < :max_day and device links first seen <= :cutoff_ts
-- to guarantee zero future data leakage during temporal train/test evaluation.

WITH scoped_tx AS (
    SELECT
        t.*,
        julianday(t.timestamp) AS jd_ts
    FROM transactions t
    WHERE t.day_index < :max_day
),
tx_gaps AS (
    SELECT
        src_account_id AS account_id,
        jd_ts,
        amount,
        tx_type,
        (jd_ts - LAG(jd_ts) OVER (PARTITION BY src_account_id ORDER BY jd_ts)) * 24.0 AS hours_since_prev_tx,
        SUM(amount) OVER (
            PARTITION BY src_account_id
            ORDER BY jd_ts
            RANGE BETWEEN 1.0 PRECEDING AND CURRENT ROW
        ) AS rolling_24h_outflow,
        COUNT(*) OVER (
            PARTITION BY src_account_id
            ORDER BY jd_ts
            RANGE BETWEEN 1.0 PRECEDING AND CURRENT ROW
        ) AS rolling_24h_count
    FROM scoped_tx
),
out_stats AS (
    SELECT
        t.src_account_id AS account_id,
        COUNT(*) AS out_tx_count,
        SUM(t.amount) AS out_amount_total,
        AVG(t.amount) AS out_amount_avg,
        MAX(t.amount) AS out_amount_max,
        SUM(CASE WHEN t.tx_type = 'p2p' THEN 1 ELSE 0 END) AS p2p_count,
        SUM(CASE WHEN t.tx_type = 'wire' THEN 1 ELSE 0 END) AS wire_count,
        SUM(CASE WHEN t.tx_type = 'ach' THEN 1 ELSE 0 END) AS ach_count,
        SUM(CASE WHEN t.tx_type = 'card' THEN 1 ELSE 0 END) AS card_count,
        SUM(CASE WHEN t.tx_type = 'refund' THEN 1 ELSE 0 END) AS refund_count,
        SUM(CASE WHEN t.tx_type = 'cashout' THEN 1 ELSE 0 END) AS cashout_count,
        SUM(CASE WHEN t.tx_type = 'refund' THEN t.amount ELSE 0.0 END) AS refund_amount_total,
        SUM(CASE WHEN t.tx_type = 'card' THEN t.amount ELSE 0.0 END) AS card_amount_total,
        SUM(CASE WHEN t.tx_type = 'cashout' THEN t.amount ELSE 0.0 END) AS cashout_amount_total,
        SUM(CASE WHEN t.hour_of_day >= 22 OR t.hour_of_day <= 5 THEN 1 ELSE 0 END) AS night_tx_count,
        SUM(t.is_international) AS intl_tx_count,
        SUM(CASE WHEN t.amount BETWEEN :struct_low AND :struct_high THEN 1 ELSE 0 END) AS structuring_tx_count,
        SUM(CASE WHEN t.amount >= :reporting_threshold THEN 1 ELSE 0 END) AS over_threshold_tx_count,
        COUNT(DISTINCT t.dst_account_id) AS unique_out_accounts,
        COUNT(DISTINCT t.merchant_id) AS unique_merchants,
        SUM(CASE WHEN m.is_high_risk_mcc = 1 THEN 1 ELSE 0 END) AS high_risk_mcc_tx_count,
        MAX(t.day_index) - MIN(t.day_index) + 1 AS active_span_days,
        COUNT(DISTINCT t.day_index) AS active_days_count,
        MIN(t.jd_ts) AS first_tx_jd,
        MAX(t.jd_ts) AS last_tx_jd
    FROM scoped_tx t
    LEFT JOIN merchants m ON m.merchant_id = t.merchant_id
    GROUP BY t.src_account_id
),
in_stats AS (
    SELECT
        dst_account_id AS account_id,
        COUNT(*) AS in_tx_count,
        SUM(amount) AS in_amount_total,
        AVG(amount) AS in_amount_avg,
        MAX(amount) AS in_amount_max,
        SUM(CASE WHEN amount BETWEEN :struct_low AND :struct_high THEN 1 ELSE 0 END) AS in_structuring_tx_count,
        COUNT(DISTINCT src_account_id) AS unique_in_accounts,
        SUM(CASE WHEN hour_of_day >= 22 OR hour_of_day <= 5 THEN 1 ELSE 0 END) AS in_night_tx_count
    FROM scoped_tx
    WHERE dst_account_id IS NOT NULL
    GROUP BY dst_account_id
),
velocity_stats AS (
    SELECT
        account_id,
        MAX(rolling_24h_outflow) AS max_24h_outflow,
        MAX(rolling_24h_count) AS max_24h_tx_count,
        MAX(COALESCE(hours_since_prev_tx, 0.0)) AS max_dormancy_gap_hours,
        AVG(CASE WHEN hours_since_prev_tx IS NOT NULL THEN hours_since_prev_tx END) AS avg_interarrival_hours
    FROM tx_gaps
    GROUP BY account_id
),
-- Compute per-device fan-out strictly using links observed up to :cutoff_ts
scoped_links AS (
    SELECT l.account_id, l.device_id, d.is_emulator, d.is_shared_household
    FROM account_device_links l
    JOIN devices d ON d.device_id = l.device_id
    WHERE l.first_seen_ts <= :cutoff_ts
),
device_fanout AS (
    SELECT
        device_id,
        COUNT(DISTINCT account_id) AS device_account_count
    FROM scoped_links
    GROUP BY device_id
),
infra_stats AS (
    SELECT
        sl.account_id,
        COUNT(DISTINCT sl.device_id) AS linked_device_count,
        MAX(df.device_account_count) AS max_device_shared_accounts,
        SUM(CASE WHEN df.device_account_count > 1 THEN df.device_account_count - 1 ELSE 0 END) AS total_device_peers,
        MAX(sl.is_emulator) AS uses_emulator,
        MAX(CASE WHEN sl.is_emulator = 1 AND df.device_account_count >= 3 THEN 1 ELSE 0 END) AS shares_emulator_cluster
    FROM scoped_links sl
    JOIN device_fanout df ON df.device_id = sl.device_id
    GROUP BY sl.account_id
),
-- Paired purchase + refund cycling with the same merchant
merchant_refund_pairs AS (
    SELECT
        src_account_id AS account_id,
        COUNT(*) AS max_merchant_refund_tx
    FROM scoped_tx
    WHERE merchant_id IS NOT NULL
      AND tx_type IN ('card', 'refund')
    GROUP BY src_account_id, merchant_id
    HAVING SUM(CASE WHEN tx_type = 'refund' THEN 1 ELSE 0 END) >= 1
       AND SUM(CASE WHEN tx_type = 'card' THEN 1 ELSE 0 END) >= 1
),
merchant_cycle_stats AS (
    SELECT
        account_id,
        COUNT(*) AS refund_cycle_merchants,
        MAX(max_merchant_refund_tx) AS max_single_merchant_cycle_tx
    FROM merchant_refund_pairs
    GROUP BY account_id
),
-- Most recent 3-day burst concentration vs account total
recent_burst AS (
    SELECT
        src_account_id AS account_id,
        SUM(CASE WHEN day_index >= (:max_day - 3) THEN amount ELSE 0.0 END) AS last_3d_outflow,
        SUM(CASE WHEN day_index >= (:max_day - 3) THEN 1 ELSE 0 END) AS last_3d_tx_count
    FROM scoped_tx
    GROUP BY src_account_id
)
SELECT
    a.account_id,
    CASE a.account_type WHEN 'retail' THEN 0 WHEN 'business' THEN 1 ELSE 2 END AS account_type_code,
    CASE a.kyc_risk_tier WHEN 'low' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END AS kyc_risk_code,
    a.opened_days_ago,
    a.declared_monthly_income,
    a.credit_limit,
    COALESCE(o.out_tx_count, 0) AS out_tx_count,
    COALESCE(o.out_amount_total, 0.0) AS out_amount_total,
    COALESCE(o.out_amount_avg, 0.0) AS out_amount_avg,
    COALESCE(o.out_amount_max, 0.0) AS out_amount_max,
    COALESCE(i.in_tx_count, 0) AS in_tx_count,
    COALESCE(i.in_amount_total, 0.0) AS in_amount_total,
    COALESCE(i.in_amount_avg, 0.0) AS in_amount_avg,
    COALESCE(o.unique_out_accounts, 0) AS unique_out_accounts,
    COALESCE(i.unique_in_accounts, 0) AS unique_in_accounts,
    COALESCE(o.unique_merchants, 0) AS unique_merchants,
    COALESCE(o.p2p_count, 0) AS p2p_count,
    COALESCE(o.wire_count, 0) AS wire_count,
    COALESCE(o.ach_count, 0) AS ach_count,
    COALESCE(o.card_count, 0) AS card_count,
    COALESCE(o.refund_count, 0) AS refund_count,
    COALESCE(o.cashout_count, 0) AS cashout_count,
    -- Ratios & behavioral anomalies
    CASE WHEN COALESCE(o.out_tx_count, 0) > 0 THEN 1.0 * o.night_tx_count / o.out_tx_count ELSE 0.0 END AS night_tx_ratio,
    CASE WHEN COALESCE(o.out_tx_count, 0) > 0 THEN 1.0 * o.intl_tx_count / o.out_tx_count ELSE 0.0 END AS intl_tx_ratio,
    CASE WHEN COALESCE(o.out_tx_count, 0) > 0 THEN 1.0 * o.high_risk_mcc_tx_count / o.out_tx_count ELSE 0.0 END AS high_risk_mcc_ratio,
    CASE WHEN COALESCE(o.out_tx_count, 0) > 0 THEN 1.0 * o.cashout_count / o.out_tx_count ELSE 0.0 END AS cashout_ratio,
    CASE WHEN COALESCE(o.out_tx_count, 0) > 0 THEN 1.0 * o.refund_count / o.out_tx_count ELSE 0.0 END AS refund_ratio,
    CASE WHEN COALESCE(o.card_amount_total, 0.0) > 0 THEN o.refund_amount_total / o.card_amount_total ELSE 0.0 END AS refund_to_card_amt_ratio,
    COALESCE(o.structuring_tx_count, 0) AS out_structuring_count,
    COALESCE(i.in_structuring_tx_count, 0) AS in_structuring_count,
    COALESCE(o.over_threshold_tx_count, 0) AS over_threshold_tx_count,
    CASE
        WHEN COALESCE(i.in_amount_total, 0.0) > 100.0
        THEN MIN(5.0, COALESCE(o.out_amount_total, 0.0) / i.in_amount_total)
        ELSE 0.0
    END AS pass_through_ratio,
    CASE
        WHEN COALESCE(o.out_amount_total, 0.0) + COALESCE(i.in_amount_total, 0.0) > 0
        THEN (COALESCE(i.in_amount_total, 0.0) - COALESCE(o.out_amount_total, 0.0))
             / (COALESCE(o.out_amount_total, 0.0) + COALESCE(i.in_amount_total, 0.0))
        ELSE 0.0
    END AS net_flow_imbalance,
    COALESCE(v.max_24h_outflow, 0.0) AS max_24h_outflow,
    COALESCE(v.max_24h_tx_count, 0) AS max_24h_tx_count,
    COALESCE(v.max_dormancy_gap_hours, 0.0) AS max_dormancy_gap_hours,
    COALESCE(v.avg_interarrival_hours, 0.0) AS avg_interarrival_hours,
    CASE WHEN a.credit_limit > 0 THEN COALESCE(v.max_24h_outflow, 0.0) / a.credit_limit ELSE 0.0 END AS max_24h_credit_util,
    CASE WHEN a.declared_monthly_income > 0 THEN COALESCE(o.out_amount_total, 0.0) / a.declared_monthly_income ELSE 0.0 END AS outflow_to_income_ratio,
    COALESCE(o.active_days_count, 0) AS active_days_count,
    COALESCE(o.active_span_days, 0) AS active_span_days,
    CASE
        WHEN COALESCE(o.active_span_days, 0) > 0
        THEN 1.0 * o.out_tx_count / o.active_span_days
        ELSE 0.0
    END AS tx_density_per_active_day,
    COALESCE(inf.linked_device_count, 0) AS linked_device_count,
    COALESCE(inf.max_device_shared_accounts, 1) AS max_device_shared_accounts,
    COALESCE(inf.total_device_peers, 0) AS total_device_peers,
    COALESCE(inf.uses_emulator, 0) AS uses_emulator,
    COALESCE(inf.shares_emulator_cluster, 0) AS shares_emulator_cluster,
    COALESCE(mc.refund_cycle_merchants, 0) AS refund_cycle_merchants,
    COALESCE(mc.max_single_merchant_cycle_tx, 0) AS max_single_merchant_cycle_tx,
    COALESCE(rb.last_3d_outflow, 0.0) AS last_3d_outflow,
    CASE
        WHEN COALESCE(o.out_amount_total, 0.0) > 0
        THEN COALESCE(rb.last_3d_outflow, 0.0) / o.out_amount_total
        ELSE 0.0
    END AS recent_3d_volume_share,
    a.ground_truth_fraud,
    a.ground_truth_ring_id,
    a.ground_truth_typology,
    a.active_window
FROM accounts a
LEFT JOIN out_stats o ON o.account_id = a.account_id
LEFT JOIN in_stats i ON i.account_id = a.account_id
LEFT JOIN velocity_stats v ON v.account_id = a.account_id
LEFT JOIN infra_stats inf ON inf.account_id = a.account_id
LEFT JOIN merchant_cycle_stats mc ON mc.account_id = a.account_id
LEFT JOIN recent_burst rb ON rb.account_id = a.account_id
ORDER BY a.account_id;
