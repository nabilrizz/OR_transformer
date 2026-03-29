# Dataset Generation Guide (CSV)

This guide is for generating transformer training data from CG iterations using:

- `Input Files/Sample 2a`
- Schedules: `4, 6, 7, 8, 12 Nov`
- `5` disruption scenarios per aircraft per schedule
- All three dual labels (`dual1`, `dual2`, `dual3`)
- Labels from **every CG iteration**

## Script

`Transformer/generate_cg_training_dataset.py`

## Run

```powershell
python Transformer/generate_cg_training_dataset.py `
  --sample-dir "Input Files/Sample 2a" `
  --dates "4,6,7,8,12" `
  --scenarios-per-aircraft 5 `
  --max-iterations 50 `
  --output-dir "Transformer/data/csv_dataset"
```

## Output CSV files

- `scenario_manifest.csv`
- `iteration_metrics.csv`
- `dual_labels.csv`
- `flight_features.csv`
- `aircraft_features.csv`
- `airport_features.csv`

## Notes

- This pipeline uses pure column generation (no local search) for training data consistency.
- Each schedule day can be used to train a separate day-specific model.
- Required Python packages include `pandas`, `openpyxl`, and `docplex`.
