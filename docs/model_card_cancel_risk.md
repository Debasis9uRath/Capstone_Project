# Model Card — Order Cancellation Risk Model

## Intended Use
- Estimates probability that an order will be cancelled (`cancel_probability`) to support proactive confirmation prompts and support prioritization at threshold `0.11`.
- Intended as a decision-support signal with human oversight; not designed for automatic punitive actions against customers or delivery partners.

## Training Data
- Trained on `data/train.csv` and evaluated on `data/test.csv` using `src/features.py` (`build_features`) while respecting Part B leakage exclusions.
- Handles class imbalance inherent to order cancellations using probability calibration/thresholding aligned with operational costs.

## Metrics (Overall and by Segment)
- **Overall Performance:** Evaluated against baseline positive rate on test split.
- **Fairness Summary by City (threshold = 0.11):** DPD = `0.0705`, Selection Ratio = `0.6541`, EOD = `0.2097`.

| City | Orders | Selection Rate | TPR | FPR | Precision |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Bengaluru` | 518 | 0.1622 | 0.4848 | 0.1402 | 0.1905 |
| `Delhi` | 450 | 0.1333 | 0.48 | 0.1129 | 0.2 |
| `Hyderabad` | 426 | 0.1526 | 0.6897 | 0.1134 | 0.3077 |
| `Mumbai` | 525 | 0.2038 | 0.6207 | 0.1794 | 0.1682 |
| `Pune` | 473 | 0.1480 | 0.5122 | 0.1134 | 0.3 |

## Limitations
- Small positive event counts per city on `data/test.csv` make city-level TPR, FPR, and precision noisy.
- Historical cancellation patterns may shift during promotional campaigns, payment outages, or severe weather.

## Ethical Considerations
- False positives can add friction for legitimate customers or trigger unnecessary outreach, while false negatives miss preventable cancellations.
- Selection rate disparities across cities (`selection_ratio < 0.80`) must be audited carefully before introducing any automated customer friction.
