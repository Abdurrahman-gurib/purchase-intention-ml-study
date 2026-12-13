# Predicting online purchase intention

Group assignment for SIS 6117 Machine Learning (MSc Artificial Intelligence, University of Mauritius): a comparative and experimental evaluation of Logistic Regression, Random Forest and a feedforward neural network on the UCI Online Shoppers Purchasing Intention dataset.

Live application: https://purchase-intention-study.onrender.com (free hosting; the first request after a period of inactivity can take up to a minute).

## Research questions

1. How does the amount of training data affect the F1 score and the training cost of each model?
2. Which class-imbalance treatment (none, class weights, random oversampling, SMOTE) gives the best precision-recall trade-off for each model?

## Repository layout

| Path | Content |
|---|---|
| `data/online_shoppers_intention.csv` | Unmodified dataset from the UCI repository (CC BY 4.0) |
| `src/mlcore.py` | Data cleaning, splitting, preprocessing, the three models, metrics, experiment logging |
| `src/stages.py` | EDA, tuning, final evaluation, RQ1 and RQ2 experiments, figures |
| `src/build_notebook.py` | Builds and executes the notebook |
| `notebooks/ml_assignment.ipynb` | Executed notebook with all outputs |
| `results/` | Tables, figures, trained models and `experiment_log.csv` |
| `app/` | Flask web application (results, experiment log, live predictions) |
| `tests/` | Browser tests (Playwright) |
| `report/` | Report, slides and experiment log document |

## Reproduce the study

Python 3.12 is required.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python src/build_notebook.py      # about 10 minutes on a laptop CPU
```

`FAST=1 python src/build_notebook.py` runs a reduced version in about three minutes. All random seeds are fixed, so the tables in `results/` are reproduced exactly for the two scikit-learn models and to within small numerical differences for the neural network.

## Run the web application

```bash
python -m app.app                 # http://127.0.0.1:5000, uses a local SQLite file
```

Set `DATABASE_URL` to a PostgreSQL connection string to use PostgreSQL. On first start the application loads `results/experiment_log.csv` into the `experiment_runs` table; each prediction is stored in the `predictions` table.

## Tests

```bash
python -m playwright install chromium
python -m pytest tests -v
```

The tests start the application against a temporary PostgreSQL server (package `pgserver`) and drive it in a headless Chromium browser. To test a deployed instance: `BASE_URL=https://your-app.onrender.com python -m pytest tests -v`.

## Deploy on Render

`render.yaml` describes one free web service and one free PostgreSQL database. In the Render dashboard choose New, Blueprint, select this repository and apply. Render builds the service, creates the database and passes its connection string to the application as `DATABASE_URL`.

## Data source

Sakar, C. and Kastro, Y. (2018) Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q
