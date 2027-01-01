"""Synthetic multi-typology financial transaction network generator.

Generates realistic retail, payroll, business, household, and P2P financial activity
alongside five coordinated fraud typologies with temporal separation so downstream
models can be evaluated inductively on completely unseen future fraud rings:
  1. circular_layering    - A -> B -> C -> ... -> A round-tripping with small fee decay
  2. mule_funnel          - Fan-in smurfing below reporting threshold -> hub -> rapid cash-out
  3. shared_infra_cluster - Coordinated cluster sharing devices/IPs and bursty cash-outs
  4. collusive_merchant   - Card-refund wash trading & triangulation around collusive merchants
  5. bust_out_syndicate   - Dormant accounts synchronously reactivated on shared infrastructure
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COUNTRIES = ["US", "US", "US", "US", "US", "GB", "CA", "DE", "SG", "MX", "BR", "AE"]
HIGH_RISK_COUNTRIES = {"MX", "BR", "AE"}
MERCHANT_CATEGORIES = [
    ("grocery", 0.04, 55.0),
    ("restaurants", 0.05, 42.0),
    ("utilities", 0.02, 130.0),
    ("ecommerce", 0.14, 95.0),
    ("travel", 0.18, 320.0),
    ("electronics", 0.28, 280.0),
    ("crypto_exchange", 0.72, 650.0),
    ("luxury_goods", 0.45, 510.0),
    ("money_services", 0.68, 420.0),
    ("pharmacy", 0.03, 48.0),
]
DEVICE_TYPES = ["ios", "android", "web_chrome", "web_safari", "desktop_app"]


@dataclass
class GeneratedDataset:
    """In-memory bundle of normalized relational tables and ring metadata."""

    accounts: pd.DataFrame
    merchants: pd.DataFrame
    devices: pd.DataFrame
    account_device_links: pd.DataFrame
    transactions: pd.DataFrame
    fraud_rings: pd.DataFrame


def _iso(base_dt: datetime, seconds_offset: float) -> str:
    return (base_dt + timedelta(seconds=float(seconds_offset))).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sample_normal_hour(rng: np.random.Generator) -> int:
    # Daytime-weighted diurnal curve
    weights = np.array(
        [
            0.5, 0.3, 0.2, 0.2, 0.3, 0.6, 1.4, 2.5,
            3.8, 4.5, 4.8, 5.2, 5.5, 5.0, 4.7, 4.6,
            5.0, 5.6, 5.4, 4.8, 3.6, 2.5, 1.6, 0.9,
        ],
        dtype=float,
    )
    weights /= weights.sum()
    return int(rng.choice(24, p=weights))


def _sample_night_hour(rng: np.random.Generator) -> int:
    hours = np.array([22, 23, 0, 1, 2, 3, 4, 5])
    probs = np.array([0.10, 0.14, 0.18, 0.18, 0.16, 0.12, 0.07, 0.05])
    return int(rng.choice(hours, p=probs))


def generate_dataset(cfg: dict[str, Any]) -> GeneratedDataset:
    """Generate a deterministic, multi-typology financial transaction network."""
    seed = int(cfg["project"]["seed"])
    rng = np.random.default_rng(seed)

    dcfg = cfg["data"]
    num_accounts = int(dcfg["num_accounts"])
    num_merchants = int(dcfg["num_merchants"])
    num_devices = int(dcfg["num_devices"])
    num_households = int(dcfg["num_legit_households"])
    sim_days = int(dcfg["simulation_days"])
    train_cutoff = int(cfg["split"]["train_day_cutoff"])
    reporting_threshold = float(dcfg["reporting_threshold"])
    struct_low = float(dcfg["structuring_low"])
    struct_high = float(dcfg["structuring_high"])

    base_dt = datetime.fromisoformat(dcfg["start_date"].replace("Z", "+00:00")).astimezone(timezone.utc)

    # 1. Accounts
    account_types = rng.choice(["retail", "business", "payroll"], size=num_accounts, p=[0.80, 0.12, 0.08])
    home_countries = rng.choice(COUNTRIES, size=num_accounts)
    opened_days_ago = np.where(
        account_types == "retail",
        rng.integers(30, 1800, size=num_accounts),
        rng.integers(180, 2600, size=num_accounts),
    )
    kyc_tiers = rng.choice(["low", "medium", "high"], size=num_accounts, p=[0.66, 0.26, 0.08])
    monthly_income = np.where(
        account_types == "retail",
        np.round(rng.lognormal(mean=8.45, sigma=0.52, size=num_accounts), 2),
        np.round(rng.lognormal(mean=10.35, sigma=0.65, size=num_accounts), 2),
    )
    credit_limit = np.round(monthly_income * rng.uniform(0.8, 3.0, size=num_accounts), 2)

    account_ids = [f"ACC_{i:05d}" for i in range(num_accounts)]
    accounts_df = pd.DataFrame(
        {
            "account_id": account_ids,
            "account_type": account_types,
            "opened_days_ago": opened_days_ago.astype(int),
            "kyc_risk_tier": kyc_tiers,
            "home_country": home_countries,
            "declared_monthly_income": monthly_income,
            "credit_limit": credit_limit,
            "is_dormant_baseline": 0,
            "ground_truth_fraud": 0,
            "ground_truth_ring_id": None,
            "ground_truth_typology": "normal",
            "active_window": "normal",
        }
    )

    # 2. Merchants
    merchant_ids = [f"MCH_{i:04d}" for i in range(num_merchants)]
    cat_indices = rng.integers(0, len(MERCHANT_CATEGORIES), size=num_merchants)
    merchant_rows = []
    merchant_avg_ticket = np.zeros(num_merchants)
    for i, mid in enumerate(merchant_ids):
        cat_name, risk_prob, avg_ticket = MERCHANT_CATEGORIES[cat_indices[i]]
        merchant_avg_ticket[i] = avg_ticket * rng.uniform(0.75, 1.35)
        merchant_rows.append(
            {
                "merchant_id": mid,
                "category": cat_name,
                "country": str(rng.choice(COUNTRIES)),
                "is_high_risk_mcc": int(rng.random() < risk_prob),
                "is_collusive": 0,
                "ring_id": None,
            }
        )
    merchants_df = pd.DataFrame(merchant_rows)

    # 3. Devices / IP prefixes
    device_ids = [f"DEV_{i:05d}" for i in range(num_devices)]
    ip_prefixes = [
        f"{int(rng.integers(10, 223))}.{int(rng.integers(0, 255))}.{int(rng.integers(0, 255))}"
        for _ in range(num_devices)
    ]
    devices_df = pd.DataFrame(
        {
            "device_id": device_ids,
            "device_type": rng.choice(DEVICE_TYPES, size=num_devices),
            "ip_prefix": ip_prefixes,
            "country": rng.choice(COUNTRIES, size=num_devices),
            "is_shared_household": 0,
            "is_emulator": rng.choice([0, 1], size=num_devices, p=[0.96, 0.04]),
        }
    )

    # 4. Baseline account-device links (including legitimate shared households!)
    link_records: list[dict[str, Any]] = []
    primary_device_by_acc: list[str] = []
    available_dev_idx = 0
    retail_indices = np.where(account_types == "retail")[0]
    rng.shuffle(retail_indices)

    assigned_household: set[int] = set()
    for h in range(min(num_households, len(retail_indices) // 3)):
        fam_size = int(rng.integers(2, 5))
        dev_idx = available_dev_idx
        available_dev_idx += 1
        devices_df.loc[dev_idx, "is_shared_household"] = 1
        did = device_ids[dev_idx]
        for member in retail_indices[h * 3 : h * 3 + fam_size]:
            if member in assigned_household:
                continue
            assigned_household.add(int(member))
            link_records.append(
                {
                    "account_id": account_ids[member],
                    "device_id": did,
                    "first_seen_ts": _iso(base_dt, -86400 * rng.integers(15, 240)),
                    "last_seen_ts": _iso(base_dt, 86400 * rng.uniform(15, sim_days - 0.1)),
                    "login_count": int(rng.integers(18, 120)),
                }
            )

    account_devices_map: dict[int, list[str]] = {i: [] for i in range(num_accounts)}
    for rec in link_records:
        account_devices_map[int(rec["account_id"].split("_")[1])].append(rec["device_id"])

    for i in range(num_accounts):
        if not account_devices_map[i]:
            did = device_ids[int(rng.integers(0, num_devices))]
            account_devices_map[i].append(did)
            link_records.append(
                {
                    "account_id": account_ids[i],
                    "device_id": did,
                    "first_seen_ts": _iso(base_dt, -86400 * rng.integers(15, 360)),
                    "last_seen_ts": _iso(base_dt, 86400 * rng.uniform(10, sim_days - 0.1)),
                    "login_count": int(rng.integers(12, 160)),
                }
            )
        # Occasional legitimate secondary device (~15% of accounts)
        if rng.random() < 0.15:
            did2 = device_ids[int(rng.integers(0, num_devices))]
            if did2 not in account_devices_map[i]:
                account_devices_map[i].append(did2)
                link_records.append(
                    {
                        "account_id": account_ids[i],
                        "device_id": did2,
                        "first_seen_ts": _iso(base_dt, -86400 * rng.integers(5, 120)),
                        "last_seen_ts": _iso(base_dt, 86400 * rng.uniform(8, sim_days - 0.1)),
                        "login_count": int(rng.integers(3, 35)),
                    }
                )
        primary_device_by_acc.append(account_devices_map[i][0])

    # Reserve disjoint account pools for fraud rings so each ring has clean ground truth.
    # Include both retail and business accounts to prevent models from taking an account_type shortcut.
    ring_cfg = dcfg["rings"]
    candidate_pool = np.where((account_types == "retail") | (account_types == "business"))[0].copy()
    rng.shuffle(candidate_pool)
    pool_cursor = 0

    def take_accounts(k: int) -> list[int]:
        nonlocal pool_cursor
        chosen = candidate_pool[pool_cursor : pool_cursor + k].tolist()
        pool_cursor += k
        return chosen

    # Reserve collusive merchants from higher-risk categories where possible
    high_risk_merchants = np.where(merchants_df["is_high_risk_mcc"].values == 1)[0].copy()
    rng.shuffle(high_risk_merchants)
    merch_cursor = 0

    def take_merchant() -> int:
        nonlocal merch_cursor
        if merch_cursor < len(high_risk_merchants):
            idx = int(high_risk_merchants[merch_cursor])
            merch_cursor += 1
            return idx
        idx = int(rng.integers(0, num_merchants))
        return idx

    tx_rows: list[dict[str, Any]] = []
    tx_counter = 0

    def add_tx(
        src_idx: int,
        dst_idx: int | None,
        merchant_idx: int | None,
        device_id: str,
        amount: float,
        tx_type: str,
        day_offset: float,
        is_fraud_tx: int = 0,
        ring_id: str | None = None,
        typology: str = "normal",
        is_international: int | None = None,
    ) -> None:
        nonlocal tx_counter
        day_clamped = float(np.clip(day_offset, 0.0, sim_days - 1e-4))
        sec = day_clamped * 86400.0
        day_idx = int(day_clamped)
        hour = int((sec % 86400.0) // 3600.0)
        if is_international is None:
            if dst_idx is not None:
                is_intl = int(home_countries[src_idx] != home_countries[dst_idx])
            elif merchant_idx is not None:
                is_intl = int(home_countries[src_idx] != merchants_df.loc[merchant_idx, "country"])
            else:
                is_intl = int(home_countries[src_idx] in HIGH_RISK_COUNTRIES)
        else:
            is_intl = int(is_international)
        tx_rows.append(
            {
                "tx_id": f"TX_{tx_counter:07d}",
                "src_account_id": account_ids[src_idx],
                "dst_account_id": account_ids[dst_idx] if dst_idx is not None else None,
                "merchant_id": merchant_ids[merchant_idx] if merchant_idx is not None else None,
                "device_id": device_id,
                "amount": round(float(max(amount, 1.0)), 2),
                "currency": "USD",
                "tx_type": tx_type,
                "timestamp": _iso(base_dt, sec),
                "day_index": day_idx,
                "hour_of_day": hour,
                "is_international": is_intl,
                "is_fraud_tx": is_fraud_tx,
                "ring_id": ring_id,
                "typology": typology,
            }
        )
        tx_counter += 1

    # Helper to register ring membership metadata
    fraud_ring_records: list[dict[str, Any]] = []
    ring_serial = 1
    bust_out_reserved: set[int] = set()
    bust_out_specs: list[tuple[str, list[int], int, int, str]] = []
    ring_member_sets: dict[str, list[int]] = {}
    ring_train_mask: dict[str, bool] = {}

    def register_ring(
        typology: str,
        members: list[int],
        start_day: int,
        end_day: int,
        description: str,
        is_train: bool,
    ) -> str:
        nonlocal ring_serial
        rid = f"RING_{ring_serial:03d}"
        ring_serial += 1
        window = "train" if is_train else "test"
        for m in members:
            accounts_df.loc[m, "ground_truth_fraud"] = 1
            accounts_df.loc[m, "ground_truth_ring_id"] = rid
            accounts_df.loc[m, "ground_truth_typology"] = typology
            accounts_df.loc[m, "active_window"] = window
        ring_member_sets[rid] = members
        ring_train_mask[rid] = is_train
        fraud_ring_records.append(
            {
                "ring_id": rid,
                "typology": typology,
                "member_count": len(members),
                "start_day": int(start_day),
                "end_day": int(end_day),
                "window": window,
                "description": description,
            }
        )
        return rid

    # 5. Pre-allocate fraud rings (split cleanly across train < train_cutoff and unseen test >= train_cutoff)
    def split_counts(total: int) -> tuple[int, int]:
        n_train = max(1, int(round(total * 0.6)))
        n_test = max(1, total - n_train)
        return n_train, n_test

    # 5a. Circular Layering / Round-Tripping Rings
    n_tr, n_te = split_counts(int(ring_cfg["circular_layering"]))
    for idx in range(n_tr + n_te):
        is_train = idx < n_tr
        size = int(rng.integers(4, 7))
        members = take_accounts(size)
        if is_train:
            s_day = int(rng.integers(2, train_cutoff - 5))
            e_day = s_day + int(rng.integers(2, 4))
        else:
            s_day = int(rng.integers(train_cutoff + 1, sim_days - 4))
            e_day = min(sim_days - 1, s_day + int(rng.integers(2, 3)))
        rid = register_ring(
            "circular_layering",
            members,
            s_day,
            e_day,
            f"{size}-hop circular layering loop with decayed round-trip transfers",
            is_train,
        )
        # 2 to 3 coordinated cycles within the active window
        n_cycles = int(rng.integers(2, 4))
        for _ in range(n_cycles):
            day_base = float(rng.uniform(s_day, max(s_day + 0.2, e_day - 0.6)))
            amt = float(rng.uniform(4200, 9600))
            t_cursor = day_base + _sample_night_hour(rng) / 24.0
            for hop in range(size):
                u = members[hop]
                v = members[(hop + 1) % size]
                amt *= float(rng.uniform(0.955, 0.992))
                tx_type = "wire" if rng.random() < 0.65 else "ach"
                add_tx(
                    u,
                    v,
                    None,
                    primary_device_by_acc[u],
                    amt,
                    tx_type,
                    t_cursor,
                    is_fraud_tx=1,
                    ring_id=rid,
                    typology="circular_layering",
                )
                t_cursor += float(rng.uniform(0.4, 3.2)) / 24.0
            # Occasional cross-chord shell hop to disguise simple ring
            if rng.random() < 0.65 and size >= 4:
                a, b = members[0], members[2]
                add_tx(
                    a,
                    b,
                    None,
                    primary_device_by_acc[a],
                    float(rng.uniform(1800, 3900)),
                    "p2p",
                    t_cursor + 0.08,
                    is_fraud_tx=1,
                    ring_id=rid,
                    typology="circular_layering",
                )

    # 5b. Mule Funnel / Smurfing (Fan-In -> Hub -> Fan-Out Cashout)
    n_tr, n_te = split_counts(int(ring_cfg["mule_funnel"]))
    for idx in range(n_tr + n_te):
        is_train = idx < n_tr
        n_feeders = int(rng.integers(5, 8))
        n_hubs = int(rng.integers(1, 3))
        n_exits = int(rng.integers(2, 4))
        members = take_accounts(n_feeders + n_hubs + n_exits)
        feeders = members[:n_feeders]
        hubs = members[n_feeders : n_feeders + n_hubs]
        exits = members[n_feeders + n_hubs :]
        if is_train:
            s_day = int(rng.integers(2, train_cutoff - 4))
            e_day = s_day + 2
        else:
            s_day = int(rng.integers(train_cutoff + 1, sim_days - 3))
            e_day = min(sim_days - 1, s_day + 2)
        rid = register_ring(
            "mule_funnel",
            members,
            s_day,
            e_day,
            f"Smurfing fan-in ({n_feeders} feeders) -> {n_hubs} mule hub(s) -> {n_exits} rapid exit(s)",
            is_train,
        )
        t_start = float(s_day) + float(rng.uniform(0.1, 0.8))
        total_by_hub = {h: 0.0 for h in hubs}
        # Smurfing deposits just below reporting threshold
        for f_acc in feeders:
            n_deposits = int(rng.integers(2, 4))
            for _ in range(n_deposits):
                h_acc = int(rng.choice(hubs))
                amt = float(rng.uniform(struct_low, struct_high))
                total_by_hub[h_acc] += amt
                add_tx(
                    f_acc,
                    h_acc,
                    None,
                    primary_device_by_acc[f_acc],
                    amt,
                    "ach" if rng.random() < 0.55 else "p2p",
                    t_start + float(rng.uniform(0.0, 0.75)),
                    is_fraud_tx=1,
                    ring_id=rid,
                    typology="mule_funnel",
                )
        # Rapid pass-through drain to exit accounts
        for h_acc in hubs:
            drain_total = total_by_hub[h_acc] * float(rng.uniform(0.91, 0.985))
            splits = rng.dirichlet(np.ones(len(exits))) * drain_total
            for ex_acc, part in zip(exits, splits):
                add_tx(
                    h_acc,
                    ex_acc,
                    None,
                    primary_device_by_acc[h_acc],
                    float(part),
                    "cashout" if rng.random() < 0.6 else "wire",
                    t_start + float(rng.uniform(0.8, 1.35)),
                    is_fraud_tx=1,
                    ring_id=rid,
                    typology="mule_funnel",
                    is_international=int(rng.random() < 0.65),
                )

    # 5c. Shared Infrastructure Coordinated Cluster (Synthetic ID / ATO Ring)
    n_tr, n_te = split_counts(int(ring_cfg["shared_infra_cluster"]))
    for idx in range(n_tr + n_te):
        is_train = idx < n_tr
        size = int(rng.integers(5, 8))
        members = take_accounts(size)
        if is_train:
            s_day = int(rng.integers(1, train_cutoff - 4))
            e_day = s_day + 3
        else:
            s_day = int(rng.integers(train_cutoff + 1, sim_days - 3))
            e_day = min(sim_days - 1, s_day + 3)
        rid = register_ring(
            "shared_infra_cluster",
            members,
            s_day,
            e_day,
            f"Coordinated {size}-account cluster sharing emulator/IP infrastructure with burst cash-outs",
            is_train,
        )
        # Create 1-2 dedicated emulator devices shared by the whole ring
        shared_devs = []
        for _ in range(2):
            dev_id = f"DEV_S{len(devices_df):04d}"
            shared_devs.append(dev_id)
            devices_df.loc[len(devices_df)] = {
                "device_id": dev_id,
                "device_type": "web_chrome",
                "ip_prefix": f"185.220.{int(rng.integers(10, 200))}",
                "country": str(rng.choice(list(HIGH_RISK_COUNTRIES))),
                "is_shared_household": 0,
                "is_emulator": 1,
            }
        # Only reveal the shared-infra links once the ring activates (so test rings are unseen in train!)
        link_ts_start = s_day * 86400.0
        for m in members:
            accounts_df.loc[m, "opened_days_ago"] = int(rng.integers(5, 45))
            accounts_df.loc[m, "kyc_risk_tier"] = str(rng.choice(["medium", "high"], p=[0.4, 0.6]))
            for sd in shared_devs:
                link_records.append(
                    {
                        "account_id": account_ids[m],
                        "device_id": sd,
                        "first_seen_ts": _iso(base_dt, link_ts_start - 3600),
                        "last_seen_ts": _iso(base_dt, (e_day + 0.8) * 86400.0),
                        "login_count": int(rng.integers(12, 42)),
                    }
                )
        # Synchronized night-time internal transfers + high-risk merchant cash-outs
        for m in members:
            dev_choice = str(rng.choice(shared_devs))
            peers = [p for p in members if p != m]
            for _ in range(int(rng.integers(2, 4))):
                peer = int(rng.choice(peers))
                t_day = float(rng.uniform(s_day, e_day)) + _sample_night_hour(rng) / 24.0
                add_tx(
                    m,
                    peer,
                    None,
                    dev_choice,
                    float(rng.uniform(1400, 4800)),
                    "p2p",
                    min(t_day, e_day + 0.9),
                    is_fraud_tx=1,
                    ring_id=rid,
                    typology="shared_infra_cluster",
                )
            for _ in range(int(rng.integers(2, 3))):
                m_idx = take_merchant()
                t_day = float(rng.uniform(s_day, e_day)) + _sample_night_hour(rng) / 24.0
                add_tx(
                    m,
                    None,
                    m_idx,
                    dev_choice,
                    float(rng.uniform(950, 3400)),
                    "cashout",
                    min(t_day, e_day + 0.9),
                    is_fraud_tx=1,
                    ring_id=rid,
                    typology="shared_infra_cluster",
                    is_international=1,
                )

    # 5d. Collusive Merchant Wash-Trading / Refund Triangulation
    n_tr, n_te = split_counts(int(ring_cfg["collusive_merchant"]))
    for idx in range(n_tr + n_te):
        is_train = idx < n_tr
        size = int(rng.integers(4, 7))
        members = take_accounts(size)
        coll_merch = take_merchant()
        merchants_df.loc[coll_merch, "is_collusive"] = 1
        merchants_df.loc[coll_merch, "is_high_risk_mcc"] = 1
        if is_train:
            s_day = int(rng.integers(3, train_cutoff - 4))
            e_day = s_day + 3
        else:
            s_day = int(rng.integers(train_cutoff + 1, sim_days - 3))
            e_day = min(sim_days - 1, s_day + 3)
        rid = register_ring(
            "collusive_merchant",
            members,
            s_day,
            e_day,
            f"Wash-trading & refund cycling across {size} buyer accounts and collusive merchant {merchant_ids[coll_merch]}",
            is_train,
        )
        merchants_df.loc[coll_merch, "ring_id"] = rid
        for m in members:
            for _ in range(int(rng.integers(3, 5))):
                amt = float(rng.uniform(1100, 3800))
                t_buy = float(rng.uniform(s_day, max(s_day + 0.4, e_day - 0.5)))
                add_tx(
                    m,
                    None,
                    coll_merch,
                    primary_device_by_acc[m],
                    amt,
                    "card",
                    t_buy,
                    is_fraud_tx=1,
                    ring_id=rid,
                    typology="collusive_merchant",
                )
                # Matched partial/full refund shortly after
                if rng.random() < 0.80:
                    add_tx(
                        m,
                        None,
                        coll_merch,
                        primary_device_by_acc[m],
                        amt * float(rng.uniform(0.88, 1.0)),
                        "refund",
                        t_buy + float(rng.uniform(1.5, 14.0)) / 24.0,
                        is_fraud_tx=1,
                        ring_id=rid,
                        typology="collusive_merchant",
                    )
            # Paired P2P settlement inside the ring
            peer = int(rng.choice([p for p in members if p != m]))
            add_tx(
                m,
                peer,
                None,
                primary_device_by_acc[m],
                float(rng.uniform(900, 2900)),
                "p2p",
                float(rng.uniform(s_day, e_day)),
                is_fraud_tx=1,
                ring_id=rid,
                typology="collusive_merchant",
            )

    # 5e. Bust-Out / Dormancy-Reactivation Syndicate
    n_tr, n_te = split_counts(int(ring_cfg["bust_out_syndicate"]))
    for idx in range(n_tr + n_te):
        is_train = idx < n_tr
        size = int(rng.integers(4, 7))
        members = take_accounts(size)
        if is_train:
            s_day = int(rng.integers(max(8, train_cutoff - 9), train_cutoff - 3))
            e_day = s_day + 2
        else:
            s_day = int(rng.integers(train_cutoff + 2, sim_days - 2))
            e_day = min(sim_days - 1, s_day + 2)
        rid = register_ring(
            "bust_out_syndicate",
            members,
            s_day,
            e_day,
            f"Dormant accounts ({size}) simultaneously reactivated for max-limit credit bust-out",
            is_train,
        )
        shared_dev = f"DEV_B{len(devices_df):04d}"
        devices_df.loc[len(devices_df)] = {
            "device_id": shared_dev,
            "device_type": "android",
            "ip_prefix": f"194.26.{int(rng.integers(10, 200))}",
            "country": str(rng.choice(list(HIGH_RISK_COUNTRIES))),
            "is_shared_household": 0,
            "is_emulator": 1,
        }
        bust_out_specs.append((rid, members, s_day, e_day, shared_dev))
        for m in members:
            bust_out_reserved.add(m)
            accounts_df.loc[m, "is_dormant_baseline"] = 1
            accounts_df.loc[m, "opened_days_ago"] = int(rng.integers(240, 900))
            link_records.append(
                {
                    "account_id": account_ids[m],
                    "device_id": shared_dev,
                    "first_seen_ts": _iso(base_dt, s_day * 86400.0 - 1800),
                    "last_seen_ts": _iso(base_dt, (e_day + 0.5) * 86400.0),
                    "login_count": int(rng.integers(8, 25)),
                }
            )
            limit = float(accounts_df.loc[m, "credit_limit"])
            burst_total = max(limit * float(rng.uniform(0.82, 0.98)), 6500.0)
            n_hits = int(rng.integers(3, 5))
            hit_amts = rng.dirichlet(np.ones(n_hits)) * burst_total
            t_hit = float(s_day) + _sample_night_hour(rng) / 24.0
            for k, h_amt in enumerate(hit_amts):
                if k % 2 == 0:
                    peer = int(rng.choice([p for p in members if p != m]))
                    add_tx(
                        m,
                        peer,
                        None,
                        shared_dev,
                        float(h_amt),
                        "wire",
                        min(t_hit + k * 0.08, e_day + 0.9),
                        is_fraud_tx=1,
                        ring_id=rid,
                        typology="bust_out_syndicate",
                        is_international=1,
                    )
                else:
                    m_idx = take_merchant()
                    add_tx(
                        m,
                        None,
                        m_idx,
                        shared_dev,
                        float(h_amt),
                        "cashout",
                        min(t_hit + k * 0.08, e_day + 0.9),
                        is_fraud_tx=1,
                        ring_id=rid,
                        typology="bust_out_syndicate",
                        is_international=1,
                    )

    # 6. Realistic Normal Background Activity (P2P social graph, retail cards, payroll, business wires)
    # Build small-world legitimate P2P neighbor lists
    p2p_neighbors: dict[int, list[int]] = {}
    for i in range(num_accounts):
        deg = int(rng.integers(2, 6)) if account_types[i] == "retail" else int(rng.integers(4, 11))
        nbrs = rng.choice(num_accounts, size=deg + 1, replace=False)
        p2p_neighbors[i] = [int(x) for x in nbrs if int(x) != i][:deg]

    non_collusive_merchants = np.where(merchants_df["is_collusive"].values == 0)[0]
    for i in range(num_accounts):
        if i in bust_out_reserved:
            # Truly dormant before bust-out: only 1 tiny keep-alive tx in first week
            add_tx(
                i,
                None,
                int(rng.choice(non_collusive_merchants)),
                primary_device_by_acc[i],
                float(rng.uniform(8.0, 42.0)),
                "card",
                float(rng.uniform(0.2, 4.0)) + _sample_normal_hour(rng) / 24.0,
            )
            continue

        atype = account_types[i]
        # Fraud ring members keep modest camouflage background activity
        is_fraud_acc = bool(accounts_df.loc[i, "ground_truth_fraud"] == 1)
        if atype == "retail":
            n_card = int(rng.integers(4, 10)) if not is_fraud_acc else int(rng.integers(2, 5))
            n_p2p = int(rng.integers(1, 5)) if not is_fraud_acc else int(rng.integers(1, 3))
        elif atype == "business":
            n_card = int(rng.integers(6, 14))
            n_p2p = int(rng.integers(6, 14))
        else:  # payroll
            n_card = int(rng.integers(2, 5))
            n_p2p = int(rng.integers(8, 18))

        for _ in range(n_card):
            m_idx = int(rng.choice(non_collusive_merchants))
            amt = float(rng.lognormal(mean=np.log(merchant_avg_ticket[m_idx]), sigma=0.55))
            day_off = float(rng.integers(0, sim_days)) + _sample_normal_hour(rng) / 24.0
            add_tx(
                i,
                None,
                m_idx,
                primary_device_by_acc[i],
                amt,
                "card",
                day_off,
            )
            # Rare normal refund (~2.5%)
            if rng.random() < 0.025:
                add_tx(
                    i,
                    None,
                    m_idx,
                    primary_device_by_acc[i],
                    amt * float(rng.uniform(0.5, 1.0)),
                    "refund",
                    min(sim_days - 0.01, day_off + float(rng.uniform(0.5, 3.0))),
                )

        for _ in range(n_p2p):
            dst = int(rng.choice(p2p_neighbors[i]))
            if atype == "retail":
                # Small realistic P2P transfers plus occasional legitimate contractor payments
                if rng.random() < 0.025:
                    amt = float(rng.uniform(struct_low, struct_high))
                else:
                    amt = float(rng.lognormal(mean=5.15, sigma=0.88))
                t_type = "p2p" if rng.random() < 0.78 else "ach"
            elif atype == "business":
                amt = float(rng.lognormal(mean=7.4, sigma=0.95))
                t_type = "ach" if rng.random() < 0.55 else "wire"
            else:
                amt = float(rng.lognormal(mean=7.8, sigma=0.45))
                t_type = "ach"
            # Occasionally exceed reporting threshold legitimately for businesses/payroll
            if atype in ("business", "payroll") and rng.random() < 0.14:
                amt = float(rng.uniform(reporting_threshold * 1.05, reporting_threshold * 3.2))
            day_off = float(rng.integers(0, sim_days)) + _sample_normal_hour(rng) / 24.0
            add_tx(i, dst, None, primary_device_by_acc[i], amt, t_type, day_off)

    # Subtle realistic camouflage: add a few normal-looking household back-and-forth splits
    # (so naive "2-cycle = fraud" produces false positives!)
    household_groups: dict[str, list[int]] = {}
    for rec in link_records[: num_households * 4]:
        did = rec["device_id"]
        idx_acc = int(rec["account_id"].split("_")[1])
        if devices_df.loc[devices_df["device_id"] == did, "is_shared_household"].any():
            household_groups.setdefault(did, []).append(idx_acc)
    for did, members in household_groups.items():
        if len(members) >= 2:
            a, b = members[0], members[1]
            d_off = float(rng.integers(1, sim_days - 2)) + _sample_normal_hour(rng) / 24.0
            add_tx(a, b, None, did, float(rng.uniform(120, 850)), "p2p", d_off)
            add_tx(b, a, None, did, float(rng.uniform(110, 780)), "p2p", d_off + 0.5)

    transactions_df = pd.DataFrame(tx_rows).sort_values("timestamp").reset_index(drop=True)
    # Deduplicate account_device_links on (account_id, device_id)
    links_df = (
        pd.DataFrame(link_records)
        .groupby(["account_id", "device_id"], as_index=False)
        .agg(
            first_seen_ts=("first_seen_ts", "min"),
            last_seen_ts=("last_seen_ts", "max"),
            login_count=("login_count", "sum"),
        )
    )
    fraud_rings_df = pd.DataFrame(fraud_ring_records)

    return GeneratedDataset(
        accounts=accounts_df,
        merchants=merchants_df,
        devices=devices_df,
        account_device_links=links_df,
        transactions=transactions_df,
        fraud_rings=fraud_rings_df,
    )


def save_dataset_csv(dataset: GeneratedDataset, export_dir: str | Path) -> Path:
    """Persist generated relational tables to CSV files for inspection/reproducibility."""
    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset.accounts.to_csv(out / "accounts.csv", index=False)
    dataset.merchants.to_csv(out / "merchants.csv", index=False)
    dataset.devices.to_csv(out / "devices.csv", index=False)
    dataset.account_device_links.to_csv(out / "account_device_links.csv", index=False)
    dataset.transactions.to_csv(out / "transactions.csv", index=False)
    dataset.fraud_rings.to_csv(out / "fraud_rings.csv", index=False)
    return out
