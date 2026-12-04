# Airline satisfaction neural network

This folder contains the completed 30-trial, five-fold search with seed 42. Trial 24 was selected. Its final model reached 96.58% accuracy on the separate test set.

| Files | Contents |
| --- | --- |
| `weights.pt`, `best_config.json`, `preprocessor.joblib` | Final PyTorch state dictionary, selected architecture and training settings, and fitted feature transformation. Training used unweighted binary cross-entropy. |
| `trial_*_fold_*.json` | One record per completed fold, including validation metrics, runtime and per-epoch history. |
| `fold_scores.csv`, `trial_summary.csv`, `manifest.json` | Fold scores, configuration rankings, and experiment settings. The original manifest lists 100 candidates. The completed search evaluated the first 30. |
| `model_comparison_folds.csv`, `test_metrics.json`, `test_predictions.csv` | Baseline comparisons, held-out test metrics and predictions. |
| `final_history.json`, `search_diagnostics.png`, `test_diagnostics.png` | Final training history and evaluation plots. |

## Reuse

To inspect results, open the CSV or JSON files directly. To predict with the saved network, run the imports and architecture definition in `notebooks/neural_network_search.ipynb`. In the notebook kernel, load the fitted transformer and model with:

```python
saved = root / "artifacts" / "neural_network"
prep = joblib.load(saved / "preprocessor.joblib")
cfg = json.loads((saved / "best_config.json").read_text())
model = network(len(prep.feature_names), cfg).cpu()
model.load_state_dict(torch.load(saved / "weights.pt", map_location="cpu", weights_only=True))
model.eval()

# passengers is a DataFrame with the original passenger feature columns.
with torch.inference_mode():
    probabilities = torch.sigmoid(model(torch.from_numpy(prep.transform(passengers)))).reshape(-1)
```

To reuse the fold results on a fresh checkout, copy the manifest and the 150 fold JSON files into `reports/neural_network/` before running the notebook. Use the original training data and matching experiment settings. The search skips saved folds. Later notebook cells still refit the final models when run.
