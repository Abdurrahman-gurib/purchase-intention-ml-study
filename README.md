# Predicting online purchase intention

Group assignment for SIS 6117 Machine Learning (MSc Artificial Intelligence, University of Mauritius): a comparative and experimental evaluation of Logistic Regression, Random Forest and a feedforward neural network on the UCI Online Shoppers Purchasing Intention dataset.

Live application: https://purchase-intention-study.onrender.com (free hosting; the first request after a period of inactivity can take up to a minute).

## Research questions

1. How does the amount of training data affect the F1 score and the training cost of each model?
2. Which class-imbalance treatment (none, class weights, random oversampling, SMOTE) gives the best precision-recall trade-off for each model?

## Project structure

```
data/raw/                  unmodified dataset from the UCI repository (CC BY 4.0)
data/processed/            cleaned table and the train / validation / test splits (written by notebooks 01 and 02)
notebooks/
    01_Data_Exploration.ipynb
    02_Data_Preprocessing.ipynb
    03_Model_Training.ipynb
    04_Research_Question_1.ipynb
    05_Research_Question_2.ipynb
    06_Final_Evaluation.ipynb
src/mlcore.py              data handling, the three models, metrics, experiment logging
src/stages.py              tuning, final evaluation, RQ1 and RQ2 experiments, figures
models/                    trained models used by the web application
results/                   tables, figures and experiment_log.csv
report/                    technical report and experiment log document (with their build scripts)
presentation/              slides (with their build script)
documentation/             supporting documents
app/                       Flask web application
tests/                     browser tests (Playwright)
```

## Run the notebooks in VS Code

Python 3.12 is required.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
```

1. Open the project folder in VS Code (File, Open Folder).
2. Open `notebooks/01_Data_Exploration.ipynb`.
3. Click **Select Kernel** (top right), choose **Python Environments**, then `.venv`.
4. Run cells one at a time with Shift+Enter, or press **Run All**.
5. Continue with notebooks 02 to 06 in order. Notebook 03 writes the selected hyperparameters that 04, 05 and 06 read.

Notebooks 03, 04 and 05 train many models and take one to five minutes each. To rebuild and execute all six from the command line: `python src/build_notebooks.py` (about 10 minutes). All random seeds are fixed, so the tables in `results/` are reproduced.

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
