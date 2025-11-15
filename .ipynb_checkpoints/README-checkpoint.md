# Student Score Prediction (AIAP-style)

## Quickstart
```bash
# 1) Update DB path in config.yaml if needed
# 2) Create artifacts and train all models
python -m src.model_training --config config.yaml

# OR single model
python -m src.train_model --config config.yaml --model rf

# 3) Predict using a trained model
python -m src.predict_model --config config.yaml --model random_forest --out_csv artifacts/predictions.csv
```
Artifacts (processed CSV, models, reports) are saved into `artifacts/`.