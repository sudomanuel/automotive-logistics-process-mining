# Data — Sources, lineage and synthetic assumptions

This document is the single source of truth for **where every column comes from**, what is real / public reference data and what is synthetic, and how to reproduce the extraction.

> **Framing:** This is an *automotive business case inspired by real industry challenges* for a premium automotive manufacturer. It does **not** use proprietary data from any specific OEM and does not claim to represent Porsche's actual operations.

---

## 1. Folder layout

```
data/
├── external/                          # Real / public reference data
│   ├── market_reference.csv           # 10 EU/EEA markets, capital, lat/lon, EU status
│   ├── plant_reference.csv            # 2 German plants, location, capacity
│   └── distance_matrix.csv            # Haversine distances plant ↔ market
├── raw/
│   └── order_to_delivery_event_log.csv  # Synthetic, calibrated event log
├── processed/
│   ├── order_to_delivery_processed.csv  # Event-level analytical dataset
│   └── order_to_delivery_cases.csv      # Case-level dataset (one row per ORD)
└── README_data.md                       # this file
```

---

## 2. External / public reference data (REAL)

### 2.1 `market_reference.csv`

| Column | Origin |
|---|---|
| `market` | Manually selected scope (10 EU/EEA markets relevant for a premium OEM). |
| `country_code` | **REST Countries API** (`cca2`). |
| `capital` | **REST Countries API** (`capital`). |
| `region` | **REST Countries API** (`subregion`). |
| `latitude`, `longitude` | **REST Countries API** (`capitalInfo.latlng`, falls back to country centroid). |
| `is_eu_member` | europa.eu (truth source, encoded manually for reproducibility). |
| `currency` | **REST Countries API** (`currencies`). |
| `population_millions` | **REST Countries API** (`population`). |

**API endpoint used:** `https://restcountries.com/v3.1/alpha/{ISO2}?fields=name,capital,latlng,capitalInfo,region,subregion,cca2,currencies,population`

**Fallback policy:** if the API is unreachable (CI offline, rate limit, network firewall), the script keeps the previously-committed CSV. The committed CSV is itself populated from the same public API — it is **not fake data**.

### 2.2 `plant_reference.csv`

Two German plants (Stuttgart, Leipzig). Coordinates and broad model specialisation come from **public industry references** (Statista, OICA, OEM annual reports). Capacity figures are *order of magnitude* values consistent with what those sources report for premium German auto plants. We do **not** claim exact figures for any specific OEM.

### 2.3 `distance_matrix.csv`

Derived deterministically from the two tables above using the **Haversine formula** between plant location and market capital. The `shipment_zone` field is rule-based:

| `shipment_zone` | Rule |
|---|---|
| `domestic` | `market == "Germany"` |
| `nearby_export` | EU member **and** distance ≤ 700 km |
| `long_distance_export` | non-EU **or** distance > 700 km |

---

## 3. Synthetic data (and *why* it's synthetic)

The event log (`data/raw/order_to_delivery_event_log.csv`) is synthetic.  
**Why:** real OEM order-to-delivery event logs are confidential and not publicly available. Process Mining literature acknowledges this (most public event logs are healthcare, banking or BPI Challenge logs — none of them automotive).

The synthetic log is **calibrated** with the real reference data above and with realistic logistics rules. Below is the full traceability.

### 3.1 Event log columns

| Column | Real / Synthetic | Calibration source |
|---|---|---|
| `case_id` | Synthetic | Sequential IDs (`ORD-100000…`). |
| `vehicle_model` | Synthetic | Drawn from plant specialisation in `plant_reference.csv`. |
| `market` | Synthetic (label) | Sampled from `market_reference.csv` with realistic premium-OEM volume weights. |
| `plant` | Synthetic (label) | `plant_reference.csv`. |
| `activity` | Synthetic | Standard OEM order-to-delivery activity list (12 activities). |
| `timestamp` | Synthetic | Lognormal durations per transition; monotonic per case. |
| `resource` | Synthetic | Internal team / line / carrier names (illustrative). |
| `delay_reason` | Synthetic | Distribution conditioned on activity, model and zone (e.g. EV models more exposed to semiconductor / battery shortages). |
| `priority` | Synthetic | Standard 72% / Express 20% / VIP 8%. |
| `order_type` | Synthetic | Standard 62% / Custom Configuration 38%. |
| `is_delayed` | Synthetic | Bernoulli per activity, calibrated probabilities. |
| `market_region` | **Real** (joined) | From `market_reference.csv`. |
| `market_distance_km` | **Real** (joined) | From `distance_matrix.csv`. |
| `shipment_zone` | **Real** (rule) | From `distance_matrix.csv`. |
| `is_eu_member` | **Real** (joined) | From `market_reference.csv`. |
| `weekday`, `month`, `quarter`, `is_weekend` | Derived | From the synthetic `timestamp`. |
| `sequence_number` | Derived | Order of events inside a case. |

### 3.2 Synthetic assumptions (transparent list)

These assumptions are encoded in `src/data_generation.py` and were chosen to mirror well-known logistics dynamics in premium automotive:

1. **Custom Configuration** orders take longer at `configuration_validated` (×1.5 baseline).
2. **Electric SUV / Performance EV** have higher delay probability at `parts_allocated` (+20%) to reflect semiconductor / battery supply pressure (Statista, ACEA reports).
3. **Plant Leipzig** has a slightly higher parts_allocated delay (+3 pp) because of its EV-heavy product mix.
4. **VIP priority** reduces delay probability (×0.55) but does not eliminate delays — it is a SLA, not a guarantee.
5. **~22%** of cases enter the `rework_if_needed` loop; rework inflates lead time by ~2 days on average.
6. **~6%** of rework cases trigger a *second* QA failure → double-rework variant.
7. **Express / VIP** orders pre-validate configuration off-line in ~10% of cases (variant where `configuration_validated` is skipped).
8. **Shipment duration** is driven by `distance_km` (≈ 2 h per 100 km, +20% for `long_distance_export`).
9. **Non-domestic markets** show more shipment variability (carrier delays, customs).
10. **Distributions are lognormal** for durations — typical for logistics times (right-skewed, long-tail).

### 3.3 Known limitations

- Single year of data (2024). No multi-year seasonality validation.
- 10 markets, 2 plants only — does not cover global markets (US, China, Middle East).
- The simulation does not model supplier-level events — `delay_reason` is the deepest granularity.
- Resource names are illustrative; no team-level scheduling is modelled.
- The model lifecycle (EV ramp-up, model end-of-life) is not modelled.

---

## 4. Reproducibility

```bash
# 1. install
pip install -r requirements.txt

# 2. extract external reference data (API + fallback)
python -m src.data_acquisition

# 3. generate the calibrated event log
python -m src.data_generation

# 4. build analytical layer
python -m src.preprocessing

# 5. KPIs + figures + (optional) ML
python -m src.kpi_calculation
python -m src.process_mining
python -m src.visualization
python -m src.modeling
```

All scripts use `RNG_SEED = 42`, so the generated event log is deterministic.

---

## 5. Data lineage diagram

```
REST Countries API ─┐
                    ├─► data/external/market_reference.csv  ─┐
Public industry refs┘                                         │
                                                              ├─► distance_matrix.csv ─┐
data/external/plant_reference.csv ───────────────────────────┘                          │
                                                                                        ▼
                                                              data/raw/order_to_delivery_event_log.csv
                                                                                        │
                                                                                        ▼
                                                              data/processed/{events,cases}.csv
                                                                                        │
                                                                                        ▼
                                                                            KPIs · process mining · ML
```
