-- FraudGraph AI - Normalized Financial Transaction Warehouse Schema (SQLite 3.35+)
-- Compatible with PostgreSQL / DuckDB with minor dialect adjustments (TEXT -> VARCHAR, REAL -> DOUBLE).

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

DROP TABLE IF EXISTS fraud_alerts;
DROP TABLE IF EXISTS model_runs;
DROP TABLE IF EXISTS account_device_links;
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS fraud_rings;
DROP TABLE IF EXISTS devices;
DROP TABLE IF EXISTS merchants;
DROP TABLE IF EXISTS accounts;

CREATE TABLE accounts (
    account_id              TEXT PRIMARY KEY,
    account_type            TEXT NOT NULL CHECK (account_type IN ('retail', 'business', 'payroll')),
    opened_days_ago         INTEGER NOT NULL CHECK (opened_days_ago >= 0),
    kyc_risk_tier           TEXT NOT NULL CHECK (kyc_risk_tier IN ('low', 'medium', 'high')),
    home_country            TEXT NOT NULL,
    declared_monthly_income REAL NOT NULL CHECK (declared_monthly_income >= 0),
    credit_limit            REAL NOT NULL CHECK (credit_limit >= 0),
    is_dormant_baseline     INTEGER NOT NULL DEFAULT 0 CHECK (is_dormant_baseline IN (0, 1)),
    ground_truth_fraud      INTEGER NOT NULL DEFAULT 0 CHECK (ground_truth_fraud IN (0, 1)),
    ground_truth_ring_id    TEXT,
    ground_truth_typology   TEXT NOT NULL DEFAULT 'normal',
    active_window           TEXT NOT NULL DEFAULT 'normal'
);

CREATE TABLE merchants (
    merchant_id       TEXT PRIMARY KEY,
    category          TEXT NOT NULL,
    country           TEXT NOT NULL,
    is_high_risk_mcc  INTEGER NOT NULL DEFAULT 0 CHECK (is_high_risk_mcc IN (0, 1)),
    is_collusive      INTEGER NOT NULL DEFAULT 0 CHECK (is_collusive IN (0, 1)),
    ring_id           TEXT
);

CREATE TABLE devices (
    device_id            TEXT PRIMARY KEY,
    device_type          TEXT NOT NULL,
    ip_prefix            TEXT NOT NULL,
    country              TEXT NOT NULL,
    is_shared_household  INTEGER NOT NULL DEFAULT 0 CHECK (is_shared_household IN (0, 1)),
    is_emulator          INTEGER NOT NULL DEFAULT 0 CHECK (is_emulator IN (0, 1))
);

CREATE TABLE fraud_rings (
    ring_id       TEXT PRIMARY KEY,
    typology      TEXT NOT NULL,
    member_count  INTEGER NOT NULL,
    start_day     INTEGER NOT NULL,
    end_day       INTEGER NOT NULL,
    window        TEXT NOT NULL,
    description   TEXT
);

CREATE TABLE transactions (
    tx_id             TEXT PRIMARY KEY,
    src_account_id    TEXT NOT NULL REFERENCES accounts(account_id),
    dst_account_id    TEXT REFERENCES accounts(account_id),
    merchant_id       TEXT REFERENCES merchants(merchant_id),
    device_id         TEXT NOT NULL REFERENCES devices(device_id),
    amount            REAL NOT NULL CHECK (amount > 0),
    currency          TEXT NOT NULL DEFAULT 'USD',
    tx_type           TEXT NOT NULL CHECK (tx_type IN ('p2p', 'wire', 'ach', 'card', 'refund', 'cashout')),
    timestamp         TEXT NOT NULL,
    day_index         INTEGER NOT NULL,
    hour_of_day       INTEGER NOT NULL CHECK (hour_of_day BETWEEN 0 AND 23),
    is_international  INTEGER NOT NULL DEFAULT 0 CHECK (is_international IN (0, 1)),
    is_fraud_tx       INTEGER NOT NULL DEFAULT 0 CHECK (is_fraud_tx IN (0, 1)),
    ring_id           TEXT REFERENCES fraud_rings(ring_id),
    typology          TEXT NOT NULL DEFAULT 'normal'
);

CREATE TABLE account_device_links (
    account_id     TEXT NOT NULL REFERENCES accounts(account_id),
    device_id      TEXT NOT NULL REFERENCES devices(device_id),
    first_seen_ts  TEXT NOT NULL,
    last_seen_ts   TEXT NOT NULL,
    login_count    INTEGER NOT NULL CHECK (login_count >= 0),
    PRIMARY KEY (account_id, device_id)
);

CREATE TABLE model_runs (
    run_id          TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    model_name      TEXT NOT NULL,
    split_name      TEXT NOT NULL,
    roc_auc         REAL,
    pr_auc          REAL,
    f1_score        REAL,
    precision_at_50 REAL,
    recall_at_50    REAL,
    params_json     TEXT
);

CREATE TABLE fraud_alerts (
    alert_id           TEXT PRIMARY KEY,
    account_id         TEXT NOT NULL REFERENCES accounts(account_id),
    detected_ring_id   TEXT,
    risk_score         REAL NOT NULL CHECK (risk_score BETWEEN 0 AND 100),
    risk_tier          TEXT NOT NULL CHECK (risk_tier IN ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW')),
    graphsage_prob     REAL NOT NULL,
    gbdt_prob          REAL NOT NULL,
    unsupervised_score REAL NOT NULL,
    sql_typology_score REAL NOT NULL,
    primary_signal     TEXT NOT NULL,
    reason_codes_json  TEXT NOT NULL,
    total_volume_usd   REAL NOT NULL,
    created_at         TEXT NOT NULL
);

-- Covering indexes for graph traversals, temporal windows, and SQL typology scans
CREATE INDEX idx_tx_src_day       ON transactions(src_account_id, day_index, timestamp);
CREATE INDEX idx_tx_dst_day       ON transactions(dst_account_id, day_index, timestamp);
CREATE INDEX idx_tx_merchant_type ON transactions(merchant_id, tx_type);
CREATE INDEX idx_tx_device        ON transactions(device_id);
CREATE INDEX idx_tx_day_amount    ON transactions(day_index, amount);
CREATE INDEX idx_links_device     ON account_device_links(device_id, first_seen_ts);
CREATE INDEX idx_alerts_score     ON fraud_alerts(risk_score DESC);
CREATE INDEX idx_alerts_ring      ON fraud_alerts(detected_ring_id);

-- Executive summary view joining alerts with account metadata
DROP VIEW IF EXISTS v_alert_queue;
CREATE VIEW v_alert_queue AS
SELECT
    fa.alert_id,
    fa.account_id,
    a.account_type,
    a.kyc_risk_tier,
    a.home_country,
    fa.detected_ring_id,
    fa.risk_score,
    fa.risk_tier,
    fa.graphsage_prob,
    fa.gbdt_prob,
    fa.unsupervised_score,
    fa.sql_typology_score,
    fa.primary_signal,
    fa.total_volume_usd,
    fa.reason_codes_json
FROM fraud_alerts fa
JOIN accounts a ON a.account_id = fa.account_id
ORDER BY fa.risk_score DESC;
