# Placement Prediction

Predicting whether a student gets placed in a job (**Placed / NotPlaced**) from academic results, skills and experience.

- **Dataset:** [Placement Prediction Dataset — Kaggle](https://www.kaggle.com/datasets/ruchikakumbhar/placement-prediction-dataset) (10,000 rows, 12 columns)
- **License:** CC0: Public Domain

## Project structure

```
README.md
notebooks/placement_prediction.ipynb   # the whole project: EDA (sections 1–14), modelling (15–19), evaluation (21–22)
```

The notebook is written in Vietnamese. When run, it downloads the data if it is not already there, then creates `data/processed/` (the split and processed data) and `figures/` (charts as PNG).

## Key results

- Final model: **Logistic Regression** (C = 0.1, 10 original features), chosen with 5-fold cross-validation and `GridSearchCV` on the train set.
- On the test set: **F1 = 0.773** (Placed class), **accuracy = 0.808**.
- Most important factor: the aptitude test score (`AptitudeTestScore`), followed by placement training and extracurricular activities.

## Setup and running

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install pandas numpy matplotlib seaborn "scikit-learn<1.10" jupyter
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/placement_prediction.ipynb
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install pandas numpy matplotlib seaborn "scikit-learn<1.10" jupyter
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/placement_prediction.ipynb
```

Or open `notebooks/placement_prediction.ipynb` in Jupyter / VS Code, select the `.venv` kernel, and choose **Run All**.

Google Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hnatien/placement-prediction/blob/main/notebooks/placement_prediction.ipynb), then choose **Runtime → Run all**. The notebook downloads the data itself, so there is nothing else to install.

Every random step uses `random_state=42`, so results are reproducible with the same library versions; other versions can shift some scores slightly.
