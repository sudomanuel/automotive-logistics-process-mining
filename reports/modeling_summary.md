# Modeling summary (delay prediction)

## LOGREG
- ROC-AUC: **0.777**
- Confusion matrix (rows=true, cols=pred):
  - [[76, 29], [87, 183]]

```
              precision    recall  f1-score   support

           0      0.466     0.724     0.567       105
           1      0.863     0.678     0.759       270

    accuracy                          0.691       375
   macro avg      0.665     0.701     0.663       375
weighted avg      0.752     0.691     0.706       375

```

## RF
- ROC-AUC: **0.721**
- Confusion matrix (rows=true, cols=pred):
  - [[46, 59], [33, 237]]

```
              precision    recall  f1-score   support

           0      0.582     0.438     0.500       105
           1      0.801     0.878     0.837       270

    accuracy                          0.755       375
   macro avg      0.691     0.658     0.669       375
weighted avg      0.740     0.755     0.743       375

```

## Top features (Random Forest)

| feature | importance |
|---|---|
| parts_allocation_duration_h | 0.4064 |
| early_stage_delay | 0.1085 |
| market_distance_km | 0.0564 |
| went_to_rework | 0.0394 |
| priority_Standard | 0.0271 |
| vehicle_model_Sports Coupe | 0.0268 |
| vehicle_model_Convertible | 0.0240 |
| order_type_Standard | 0.0236 |
| vehicle_model_Electric SUV | 0.0230 |
| vehicle_model_Luxury Sedan | 0.0219 |
| order_type_Custom Configuration | 0.0208 |
| priority_VIP | 0.0207 |
| priority_Express | 0.0201 |
| vehicle_model_Premium SUV | 0.0198 |
| vehicle_model_Performance EV | 0.0193 |
