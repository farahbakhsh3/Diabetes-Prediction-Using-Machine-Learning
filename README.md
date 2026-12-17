# Diabetes Prediction Using Machine Learning

This repository contains a modular machine-learning workflow for binary diabetes classification using the Pima Indians Diabetes Dataset. It includes exploratory visualizations, preprocessing pipelines, model comparison, a separate MLP tuning script, and a prediction example.

> This is an educational machine-learning project. Its predictions are not a medical diagnosis and must not be used to make clinical decisions.

## Project overview

The target column is `Outcome` (`0` = no diabetes, `1` = diabetes). The input features are:

- `Pregnancies`
- `Glucose`
- `BloodPressure`
- `SkinThickness`
- `Insulin`
- `BMI`
- `DiabetesPedigreeFunction`
- `Age`

The training workflow compares Gaussian Naive Bayes, K-nearest neighbors, support vector machine, decision tree, random forest, and multilayer perceptron models. It uses five-fold cross-validation and selects the model with the highest mean F1-score before fitting that model on the full dataset.

## Repository structure

```text
.
├── data/
│   └── diabetes.csv
├── figures/
├── models/
│   └── best_model.joblib
├── notebook/
│   └── main.ipynb
├── src/
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── models.py
│   ├── predict.py
│   ├── train.py
│   ├── tune.py
│   └── visualization.py
├── requirements.txt
└── README.md
```

## Requirements and installation

- Python 3
- Dependencies listed in `requirements.txt`

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The visualization module imports Seaborn directly. It is included in `requirements.txt` so a clean installation provides every third-party library imported by the training workflow.

## Train and compare models

Run this command from the repository root:

```bash
python src/train.py
```

The script loads `data/diabetes.csv`, creates exploratory plots in `figures/plots/`, evaluates the configured models with five-fold cross-validation, selects the model with the highest mean F1-score, fits it on the complete dataset, and writes `models/best_model.joblib`.

The data loader treats zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` as missing. The model pipelines apply median imputation; scaling is applied to models that are sensitive to feature magnitude. These transformations are fitted within each cross-validation fold.

## Tune the MLP model separately

The repository also provides an independent MLP tuning script:

```bash
python src/tune.py
```

It uses `GridSearchCV` with five-fold cross-validation to evaluate the configured hidden-layer sizes and learning rates. This script tunes the MLP specifically; it is not called by `train.py`, does not tune whichever model wins model comparison, and does not replace `models/best_model.joblib`.

## Run the prediction example

After a model has been created by the training script, run:

```bash
python src/predict.py
```

The current prediction script loads `models/best_model.joblib` and evaluates a fixed example row defined in the script. It is a demonstration, not an interactive command-line interface.

## Evaluation

The model comparison reports mean accuracy, F1-score, and ROC-AUC across five folds. F1-score is used for model selection. Results can vary with data, library versions, and model randomness; they should not be interpreted as evidence of clinical performance.

## License

GPL-3.0. See [LICENSE](LICENSE).
