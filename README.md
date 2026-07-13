# Bank Churn ML

Machine learning project for predicting customer churn at a bank, using the
[Churn Modelling dataset](Churn_Modelling.csv).

## Dataset

`Churn_Modelling.csv` contains 10,000 bank customer records with the
following fields:

- `RowNumber`, `CustomerId`, `Surname` — identifiers (dropped before modeling)
- `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`,
  `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary` — features
- `Exited` — target label (1 = customer churned, 0 = retained)

## Project structure

- `main.ipynb` — end-to-end notebook: data exploration, preprocessing
  (label/one-hot encoding, scaling), model training/comparison
  (Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost), and
  handling class imbalance with `scale_pos_weight`
- `Churn_Modelling.csv` — source dataset
- `Pipfile` / `Pipfile.lock` — Python dependencies (managed with `pipenv`)

## Setup

Requires Python 3.12 and [`pipenv`](https://pipenv.pypa.io/).

```bash
pipenv install --dev
pipenv run jupyter notebook main.ipynb
```

## Approach

1. Explore and clean the data, dropping non-predictive identifier columns.
2. Encode categorical features (`Gender` via label encoding, `Geography`
   via one-hot encoding).
3. Split into train/test sets (stratified on `Exited`) and scale features
   for linear/distance-based models.
4. Train and compare several classifiers on accuracy, precision, recall,
   and F1-score.
5. Address class imbalance in the target by weighting the positive class
   (`scale_pos_weight`) when training XGBoost.
6. Inspect feature importances and churn rates across key segments
   (e.g. number of products, activity status, age group, geography).
