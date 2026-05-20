# Executive Summary — Order-to-Delivery Process Mining

**Business case:** premium automotive manufacturer, inspired by real industry challenges. 10 EU/EEA markets, 2 German plants, 6 vehicle models.

---

## 1. Problem
End-to-end Order-to-Delivery (O2D) lead time is the single most visible operational KPI for a premium OEM. We want to **identify the bottlenecks, the markets, and the configurations** that should be prioritised to reduce delays.

## 2. Data used
| Layer | What | Source |
|---|---|---|
| **External (real)** | 10 EU/EEA markets — capitals, lat/lon, EU status, currency | REST Countries API (`/v3.1/alpha/{code}`) with bundled fallback |
| **External (real)** | 2 German plants — location, capacity, specialisation | Public industry references (Statista, OICA) |
| **External (real, derived)** | 20 plant-market distances + shipment zone | Haversine formula |
| **Internal (synthetic, calibrated)** | 16,852 events across 1,500 cases | Synthetic event log, calibrated by all the external data above + realistic logistics rules |

The synthetic part is necessary because no automotive OEM publishes raw O2D event logs. Every synthetic rule is documented in `data/README_data.md`.

## 3. Headline findings
- **Average lead time:** 10.86 days (median 10.4, P90 14.1).
- **Overall delay rate:** 71.9 % of cases experience at least one delayed activity.
- **22.9 %** of cases enter the rework loop, which adds **~1.9 days** to median lead time.

### Top 5 bottlenecks (mean duration per step)
| Rank | Activity | Mean duration (h) |
|---|---|---|
| 1 | production_scheduled → parts_allocated | **53.1** |
| 2 | paint_shop_completed → final_assembly_completed | **45.5** |
| 3 | rework_if_needed → vehicle_released | 45.1 |
| 4 | body_shop_started → paint_shop_completed | 39.8 |
| 5 | configuration_validated → production_scheduled | 31.5 |

### Where delays concentrate
- **Most delayed market:** Poland (82.4 %), Switzerland (79.2 %), Spain (76.8 %).  
  → all long-distance / non-EU shipment zones.
- **Most delayed plant:** **Plant Leipzig (75.7 %)** vs Plant Stuttgart (68.6 %) — consistent with Leipzig's EV-heavy mix.
- **Most delayed models:** **Performance EV (79.7 %)** and Electric SUV (75.8 %) — semiconductor & battery supply pressure.
- **Custom Configuration** orders take +1.5 days vs Standard (11.8 vs 10.3 days).

### Top delay reasons (share of delayed events)
1. supplier_delay — 25.8 %
2. production_overload — 20.4 %
3. paint_defect_rework — 13.2 %
4. logistics_carrier_delay — 12.4 %
5. qa_failure — 12.3 %

## 4. Recommendations
1. **Target parts allocation as priority #1.** It is the longest step and drives the EV-related delay concentration. Recommended actions: dual-source semiconductors, safety-stock thresholds at plant Leipzig, weekly S&OP review for EV lines.
2. **Tackle paint-shop variability.** The paint step is the #2 bottleneck *and* the source of ~13 % of delays. Tighter SPC on paint cells and a faster rework-routing rule would address both.
3. **Differentiate by shipment zone.** Long-distance export (Spain, Poland, UK, Italy, Switzerland) shows +7.7 pp delay rate vs domestic. Negotiate dedicated lanes with logistics partners for these corridors.
4. **Custom Configuration SLA.** Surface a transparent +1.5 day SLA for Custom orders and trigger express handling rules earlier in the funnel.

## 5. Expected impact
A conservative estimate assuming **−15 % time at parts_allocated** and **−10 % time at paint_shop**:

| Step | Current (h) | Target (h) | Δ |
|---|---|---|---|
| production_scheduled → parts_allocated | 53.1 | 45.1 | −8.0 |
| paint_shop_completed → final_assembly_completed | 45.5 | 41.0 | −4.5 |

**Total mean lead time reduction:** ~0.5 day per car (~5 %). Across 180k+ premium units / year this is **~25,000 vehicle-days** of lead time recovered annually.

## 6. ML supplement
A Random-Forest classifier predicting `is_delayed_case` reaches **ROC-AUC 0.72** (Logistic Regression 0.78), with the top predictors being `parts_allocation_duration_h`, `went_to_rework`, `market_distance_km` and `shipment_zone` — fully consistent with the process-mining findings above.
