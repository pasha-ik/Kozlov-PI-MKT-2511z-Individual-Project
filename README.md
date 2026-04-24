# Automatic Document Annotation: Individual Project

Public repository for the individual project on automatic document annotation and structured analysis of experimental logs.

The repository intentionally contains only sanitized analytical materials:

- `analysis/recompute_summary.py` - reproducible metric recalculation from the CSV dataset.
- `data/experiment_turns_dataset.csv` - anonymized turn-level analytical dataset.
- `data/analysis_summary.json` - calculated metrics and statistical test result.
- `figures/*.png` - EDA and analytical visualizations.
- `dashboard.html` - local HTML dashboard prototype.

Raw application logs, runtime databases, generated documents, user profiles, tokens, local paths, and other sensitive project files are not included.

## Reproduce Metrics

```bash
python3 analysis/recompute_summary.py --input data/experiment_turns_dataset.csv --output data/analysis_summary.recomputed.json
```

Key values from the published dataset:

- `accuracy_strict`: 0.529
- `accuracy_partial`: 0.840
- mean latency: 10872.4 ms
- 95th percentile latency: 37349.0 ms
- one-sided binomial test p-value for `accuracy > 0.5`: 0.0357
