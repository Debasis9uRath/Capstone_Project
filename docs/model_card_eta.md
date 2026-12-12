# Model Card — Order Delivery ETA Model

## Intended Use
- Predicts order delivery time in minutes (`eta_minutes`) for active food delivery orders in Zomato Order Intelligence & Support.
- Intended for customer ETA display, dispatch estimation, and operational monitoring; not intended for safety-critical or autonomous vehicle routing.

## Training Data
- Trained on `data/train.csv` and evaluated on `data/test.csv` using feature engineering from `src/features.py` (`build_features`) with leakage-safe preprocessing.
- Columns identified as post-outcome or operational confounders in the Part B leakage register are excluded from model features while still tracked in data drift monitoring.

## Metrics (Overall and by Segment)
- **Overall Performance:** Evaluated against baseline on test split.
- **Segment Monitoring:** Evaluated across cities, weather regimes (`clear`, `rain`, `heavy_rain`), and distance/load buckets to detect tail-latency or regional degradation.

## Limitations
- Accuracy can degrade during sudden weather shifts (such as `heavy_rain` spikes), unrecorded restaurant prep delays, or out-of-distribution distances.
- Point predictions do not capture full uncertainty intervals unless paired with quantile or residual bounds.

## Ethical Considerations
- Over-optimistic ETA estimates can frustrate customers and pressure delivery partners; conservative buffers and transparent communication help avoid unfair operational burden.
- Regional differences in order density or road conditions should be interpreted alongside operational context rather than treated as rider underperformance.
