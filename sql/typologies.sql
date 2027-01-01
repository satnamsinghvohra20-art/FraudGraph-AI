-- FraudGraph AI - Analytical SQL Fraud Typology Query Suite
-- Each named block (`-- @name: <key>`) is loaded and executed by fraudgraph.database.

-- @name: circular_layering_cycles
-- Recursive CTE detecting 3- to 5-hop directed cycles returning to the origin account
-- within a 72-hour rolling transfer chain (classic AML round-tripping / layering).
WITH edges AS (
    SELECT
        src_account_id AS src,
        dst_account_id AS dst,
        amount,
        julianday(timestamp) AS jd_ts,
        tx_id
    FROM transactions
    WHERE dst_account_id IS NOT NULL
      AND src_account_id <> dst_account_id
      AND day_index < :max_day
      AND amount >= 1000.0
),
cycle_walk(origin, curr, depth, path, start_jd, last_jd, min_amt, max_amt, total_amt) AS (
    SELECT
        src,
        dst,
        1,
        '|' || src || '|' || dst || '|',
        jd_ts,
        jd_ts,
        amount,
        amount,
        amount
    FROM edges
    UNION ALL
    SELECT
        cw.origin,
        e.dst,
        cw.depth + 1,
        cw.path || e.dst || '|',
        cw.start_jd,
        e.jd_ts,
        MIN(cw.min_amt, e.amount),
        MAX(cw.max_amt, e.amount),
        cw.total_amt + e.amount
    FROM cycle_walk cw
    JOIN edges e
      ON e.src = cw.curr
     AND e.jd_ts >= cw.last_jd
     AND (e.jd_ts - cw.start_jd) <= 3.0
    WHERE cw.curr <> cw.origin
      AND cw.depth < 5
      AND (
          e.dst = cw.origin
          OR INSTR(cw.path, '|' || e.dst || '|') = 0
      )
      AND (e.amount BETWEEN cw.min_amt * 0.72 AND cw.max_amt * 1.15)
)
SELECT
    origin AS anchor_account_id,
    depth AS cycle_hops,
    path AS cycle_path,
    ROUND((last_jd - start_jd) * 24.0, 2) AS duration_hours,
    ROUND(total_amt, 2) AS total_cycle_volume,
    ROUND(min_amt / NULLIF(max_amt, 0), 3) AS amount_retention_ratio
FROM cycle_walk
WHERE curr = origin
  AND depth >= 3
ORDER BY total_amt DESC
LIMIT 200;

-- @name: smurfing_structuring
-- Detects accounts receiving or sending multiple structured sub-threshold transfers
-- whose cumulative sum crosses the reporting limit (e.g., $10,000) inside 48 hours.
WITH sub_threshold AS (
    SELECT
        src_account_id,
        dst_account_id,
        amount,
        timestamp,
        julianday(timestamp) AS jd_ts
    FROM transactions
    WHERE dst_account_id IS NOT NULL
      AND day_index < :max_day
      AND amount BETWEEN :struct_low AND :struct_high
),
windowed AS (
    SELECT
        dst_account_id AS account_id,
        src_account_id,
        amount,
        COUNT(*) OVER (
            PARTITION BY dst_account_id
            ORDER BY jd_ts
            RANGE BETWEEN 2.0 PRECEDING AND CURRENT ROW
        ) AS tx_in_48h,
        SUM(amount) OVER (
            PARTITION BY dst_account_id
            ORDER BY jd_ts
            RANGE BETWEEN 2.0 PRECEDING AND CURRENT ROW
        ) AS amt_in_48h
    FROM sub_threshold
)
SELECT
    account_id,
    COUNT(*) AS structured_in_tx_count,
    COUNT(DISTINCT src_account_id) AS unique_structuring_senders,
    MAX(tx_in_48h) AS peak_48h_tx_count,
    ROUND(MAX(amt_in_48h), 2) AS peak_48h_structured_volume
FROM windowed
GROUP BY account_id
HAVING peak_48h_tx_count >= 3
   AND peak_48h_structured_volume >= :reporting_threshold * 1.5
ORDER BY peak_48h_structured_volume DESC;

-- @name: mule_funnel_hubs
-- Identifies fan-in / fan-out mule aggregation hubs with rapid pass-through behavior.
WITH inflow AS (
    SELECT
        dst_account_id AS account_id,
        COUNT(*) AS in_tx_count,
        COUNT(DISTINCT src_account_id) AS fan_in_senders,
        SUM(amount) AS total_inflow,
        SUM(CASE WHEN amount BETWEEN :struct_low AND :struct_high THEN 1 ELSE 0 END) AS struct_in_count
    FROM transactions
    WHERE dst_account_id IS NOT NULL
      AND day_index < :max_day
    GROUP BY dst_account_id
),
outflow AS (
    SELECT
        src_account_id AS account_id,
        COUNT(*) AS out_tx_count,
        COUNT(DISTINCT dst_account_id) AS fan_out_receivers,
        SUM(amount) AS total_outflow,
        SUM(CASE WHEN tx_type IN ('cashout', 'wire') THEN 1 ELSE 0 END) AS high_risk_exit_tx
    FROM transactions
    WHERE dst_account_id IS NOT NULL
      AND day_index < :max_day
    GROUP BY src_account_id
)
SELECT
    i.account_id,
    i.fan_in_senders,
    o.fan_out_receivers,
    i.struct_in_count,
    o.high_risk_exit_tx,
    ROUND(i.total_inflow, 2) AS total_inflow,
    ROUND(o.total_outflow, 2) AS total_outflow,
    ROUND(o.total_outflow / NULLIF(i.total_inflow, 0), 3) AS pass_through_ratio
FROM inflow i
JOIN outflow o ON o.account_id = i.account_id
WHERE i.fan_in_senders >= 4
  AND o.fan_out_receivers >= 2
  AND (o.total_outflow / NULLIF(i.total_inflow, 0)) BETWEEN 0.72 AND 1.18
  AND i.total_inflow >= 25000.0
ORDER BY i.total_inflow DESC;

-- @name: shared_device_rings
-- SQL self-join graph projection exposing account clusters sharing emulator/high-risk devices.
WITH active_links AS (
    SELECT l.account_id, l.device_id, d.ip_prefix, d.is_emulator, d.country
    FROM account_device_links l
    JOIN devices d ON d.device_id = l.device_id
    WHERE l.first_seen_ts <= :cutoff_ts
)
SELECT
    al.device_id,
    al.ip_prefix,
    al.country,
    al.is_emulator,
    COUNT(DISTINCT al.account_id) AS linked_accounts,
    GROUP_CONCAT(DISTINCT al.account_id) AS account_ids_csv
FROM active_links al
GROUP BY al.device_id, al.ip_prefix, al.country, al.is_emulator
HAVING COUNT(DISTINCT al.account_id) >= 3
ORDER BY al.is_emulator DESC, linked_accounts DESC;

-- @name: collusive_merchants
-- Detects merchants exhibiting abnormally high refund-to-card cycling across a narrow buyer ring.
SELECT
    t.merchant_id,
    m.category,
    m.is_high_risk_mcc,
    COUNT(DISTINCT t.src_account_id) AS unique_buyers,
    SUM(CASE WHEN t.tx_type = 'card' THEN 1 ELSE 0 END) AS card_tx_count,
    SUM(CASE WHEN t.tx_type = 'refund' THEN 1 ELSE 0 END) AS refund_tx_count,
    ROUND(SUM(CASE WHEN t.tx_type = 'card' THEN t.amount ELSE 0.0 END), 2) AS gross_card_volume,
    ROUND(SUM(CASE WHEN t.tx_type = 'refund' THEN t.amount ELSE 0.0 END), 2) AS gross_refund_volume,
    ROUND(
        1.0 * SUM(CASE WHEN t.tx_type = 'refund' THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN t.tx_type = 'card' THEN 1 ELSE 0 END), 0),
        3
    ) AS refund_rate
FROM transactions t
JOIN merchants m ON m.merchant_id = t.merchant_id
WHERE t.day_index < :max_day
  AND t.tx_type IN ('card', 'refund')
GROUP BY t.merchant_id, m.category, m.is_high_risk_mcc
HAVING refund_tx_count >= 4
   AND refund_rate >= 0.40
ORDER BY gross_refund_volume DESC;

-- @name: bust_out_reactivation
-- Identifies dormant accounts abruptly reactivated with near-limit bursts of transfers/cash-outs.
WITH ordered_tx AS (
    SELECT
        src_account_id AS account_id,
        amount,
        tx_type,
        julianday(timestamp) AS jd_ts,
        (julianday(timestamp) - LAG(julianday(timestamp)) OVER (
            PARTITION BY src_account_id ORDER BY julianday(timestamp)
        )) AS gap_days
    FROM transactions
    WHERE day_index < :max_day
),
agg AS (
    SELECT
        account_id,
        MAX(COALESCE(gap_days, 0.0)) AS max_dormancy_gap_days,
        SUM(amount) AS total_outflow,
        SUM(CASE WHEN tx_type IN ('cashout', 'wire') THEN amount ELSE 0.0 END) AS high_risk_outflow,
        COUNT(*) AS tx_count
    FROM ordered_tx
    GROUP BY account_id
)
SELECT
    a.account_id,
    a.opened_days_ago,
    ROUND(a.credit_limit, 2) AS credit_limit,
    ROUND(agg.max_dormancy_gap_days, 2) AS max_dormancy_gap_days,
    ROUND(agg.total_outflow, 2) AS total_outflow,
    ROUND(agg.total_outflow / NULLIF(a.credit_limit, 0), 3) AS credit_utilization_ratio,
    agg.tx_count
FROM agg
JOIN accounts a ON a.account_id = agg.account_id
WHERE agg.max_dormancy_gap_days >= 6.0
  AND (agg.total_outflow / NULLIF(a.credit_limit, 0)) >= 0.70
  AND agg.high_risk_outflow >= 2500.0
ORDER BY credit_utilization_ratio DESC;

-- @name: sar_queue_summary
-- Ring-level executive summary ranking flagged coordinated fraud rings for SAR investigation.
SELECT
    detected_ring_id AS ring_id,
    COUNT(*) AS flagged_accounts,
    ROUND(AVG(risk_score), 2) AS avg_risk_score,
    ROUND(MAX(risk_score), 2) AS max_risk_score,
    SUM(CASE WHEN risk_tier = 'CRITICAL' THEN 1 ELSE 0 END) AS critical_count,
    ROUND(SUM(total_volume_usd), 2) AS ring_volume_usd
FROM fraud_alerts
WHERE detected_ring_id IS NOT NULL
  AND risk_tier IN ('CRITICAL', 'HIGH')
GROUP BY detected_ring_id
ORDER BY max_risk_score DESC, ring_volume_usd DESC;
