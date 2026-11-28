# Time Series Energy Analysis

This project trains an energy demand forecasting model and an anomaly detector
from the UCI household power consumption dataset.

## Project structure

- `models/data_utils.py`: shared data loading and resampling utilities
- `models/energyPredictor.py`: LightGBM 15/30/60-minute forecasting models
- `models/analomolyDetector.py`: contextual z-score and Isolation Forest detector
- `models/saved-models/`: generated model artifacts
- `notebooks/model_usage.ipynb`: examples for loading and using the saved models

## Setup

Python 3.10 or newer is recommended.

```bash
cd /path/to/TS/Time-Series-Analysis
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place `household_power_consumption.txt` beside this repository in `/path/to/TS/`,
or pass `--data /path/to/household_power_consumption.txt` when training.

## Train the models

From the project directory:

```bash
python models/energyPredictor.py
python models/analomolyDetector.py
```

To use a dataset outside the default location:

```bash
python models/energyPredictor.py --data /absolute/path/to/household_power_consumption.txt
python models/analomolyDetector.py --data /absolute/path/to/household_power_consumption.txt
```

The command-line scripts create these artifacts:

- `models/saved-models/energymodels.joblib`
- `models/saved-models/energymodels_metadata.joblib`
- `models/saved-models/anomalydetector.joblib`

## Use as Python modules

```python
from models.energyPredictor import get_model
from models.analomolyDetector import get_anomaly_artifact

forecast_models = get_model()
anomaly_artifact = get_anomaly_artifact()

print(forecast_models.keys())
print(anomaly_artifact["contextual_cutoff"])
```

The notebook `notebooks/model_usage.ipynb` demonstrates loading both artifacts,
examining test predictions and flags, and making a simple forecast with a
prepared feature row.

## Notes

- Data is resampled to 15-minute intervals.
- Forecasts use chronological 70/15/15 train/validation/test splits.
- Anomaly features and normalization are strictly causal.
- Re-running a training script overwrites the corresponding model artifacts.
