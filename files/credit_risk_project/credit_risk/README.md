# Credit Risk Prediction

Predicts whether a loan applicant is a bad credit risk (German Credit data, 1,000 rows).

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Method
Stratified 80/20 split, preprocessing inside a pipeline (no leakage), three models
compared by 5-fold cross-validation, then one test-set evaluation.

## Limitations
Small, old dataset. Scores are not calibrated probabilities. Dropping age, sex and
nationality fields does not guarantee fairness, since other features can act as proxies.

## Data source
UCI Statlog German Credit, CSV copy from github.com/selva86/datasets.
