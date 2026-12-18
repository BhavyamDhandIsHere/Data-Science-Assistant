# Autonomous Data Science Assistant

An end-to-end **human-in-the-loop** Autonomous Data Science Assistant that inspects tabular datasets, recommends leak-free preprocessing, trains and compares **Classical ML** (`scikit-learn`) and **Deep Learning** (`PyTorch` Tabular MLP) models, and produces Markdown + self-contained HTML reports with charts and an approval audit trail.

## Features

- **Automated Dataset Inspection**: Profiles row/column dimensions, duplicates, inferred column types (numeric, categorical, boolean, datetime, identifier, constant, text), missingness, skewness, IQR outliers, target task inference, and class imbalance warnings.
- **Rule-Based Advisor (+ Optional LLM Enhancement)**: Generates explainable recommendations out of the box with zero API keys, and optionally enhances summaries via `GEMINI_API_KEY` or `OPENAI_API_KEY`.
- **Four Explicit Human Approval Gates**:
  1. **Gate 1 — Problem Framing**: Confirm or override target column, task type (`classification` / `regression`), primary metric, and ignored columns.
  2. **Gate 2 — Preprocessing Plan**: Review and adjust duplicate removal, dropped columns, imputation, IQR outlier clipping, scaling, encoding, test split, and CV folds.
  3. **Gate 3 — Candidate Model Selection**: Enable/disable models and tune hyperparameters for Logistic/Ridge Regression, Random Forest, HistGradientBoosting, SVM/SVR, and **PyTorch Tabular MLP**.
  4. **Gate 4 — Champion & Report Approval**: Compare CV & test metrics, confusion matrix / residual plots, feature importances, and PyTorch epoch learning curves, then approve or override the champion model before report export.
- **Reproducible Artifacts**: Exports `report.md`, self-contained `report.html`, PNG diagnostic charts, serialized `.joblib` preprocessing+model pipelines, and `session.json` audit logs under `outputs/<run_id>/`.

## Project Structure

```text
├── app.py                        # Interactive Streamlit web application
├── pyproject.toml                # Project metadata & pytest configuration
├── requirements.txt              # Python dependencies
├── data/                         # Sample CSV datasets (generated on demand)
└── src/adsa/
    ├── advisor.py                # Problem framing, preprocessing & model recommendations
    ├── cli.py                    # Interactive Rich/Typer CLI runner
    ├── inspector.py              # Statistical profiling & data quality warnings
    ├── llm.py                    # Optional Gemini/OpenAI narrative enhancer
    ├── orchestrator.py           # Stateful workflow & human approval gates
    ├── preprocessor.py           # Leak-free sklearn ColumnTransformer & IQRClipper
    ├── reporter.py               # Markdown + HTML report & matplotlib chart generator
    ├── samples.py                # Built-in sample datasets (churn, housing, UCI)
    ├── state.py                  # Pydantic workflow schemas & audit trail models
    ├── trainer.py                # Cross-validation, training, evaluation & bundling
    └── models/
        └── pytorch_mlp.py        # Sklearn-compatible PyTorch Tabular MLP classifier/regressor
```

## Quickstart

### Environment Setup

### Prerequisites

- Python 3.10 or higher

a. Clone the repository

```bash
git clone https://github.com
cd repository-name
```

b. Create and activate a virtual environment
**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (Command Prompt / PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

c. Install dependencies

```bash
pip install -r requirements.txt
```

### 1. Run the Streamlit Web App

```powershell
streamlit run app.py
```

### 2. Run the Interactive CLI

```powershell
# Interactive mode with human approval prompts at each gate
$env:PYTHONPATH="src"; python -m adsa run --sample customer_churn

# Regression example on a custom CSV
$env:PYTHONPATH="src"; python -m adsa run --data data/housing_prices.csv --target price_k

# Non-interactive batch mode
$env:PYTHONPATH="src"; python -m adsa run --sample housing_prices --auto-approve
```

### 3. Optional LLM Narrative Enrichment

Set either environment variable before launching the app or CLI (or enter the key in the Streamlit sidebar):

```powershell
$env:GEMINI_API_KEY="your-key"
# or
$env:OPENAI_API_KEY="your-key"
```

## Running Tests

```powershell
pytest
```
