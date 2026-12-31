# Student Performance Prediction

Multiclass scikit-learn pipeline and Streamlit UI that classifies student grades (`Excellent`, `Good`, `Average`, `Below Average`, `Poor`) from study habits, attendance, prior grades, and lifestyle inputs.

> Note: This is an exploratory learning project backed by a synthetic 500-row dataset (`src/create_dataset.py`), not real institutional student records. Accuracy metrics reflect how closely candidate models recover the data generator's linear scoring rules plus Gaussian noise.

## Pipeline Overview

- `src/create_dataset.py`: Generates `data/student_data.csv` (500 synthetic records) using weighted prior grades, attendance, study hours, sleep, internet access, extracurricular hours, and `Normal(0, 4.5)` noise.
- `src/feature_engineering.py`: Adds three derived numerical features:
  - `study_efficiency = (study_hours / 50.0) * (attendance / 100.0)`
  - `academic_balance = 0.65 * clip(hours_sleep / 9.0, 0, 1) + 0.35 * (1.0 - clip(extracurricular_hours / 20.0, 0, 1))`
  - `performance_momentum = 0.55 * (previous_grade / 100.0) + 0.45 * (attendance / 100.0)`
- `src/preprocessing.py`: Imputes missing numerical fields (mean), applies `StandardScaler`, and label-encodes categorical columns with unknown-category fallback during inference.
- `src/train_models.py`: Compares Logistic Regression, Random Forest, and Gradient Boosting using 5-fold cross-validation and weighted F1 on a stratified 80/20 split, then saves serialized artifacts under `models/`.
- `src/hyperparameter_tuning.py`: Runs `GridSearchCV` over the winning model family and writes `models/best_model_tuned.pkl`.
- `app.py`: Streamlit app that loads the saved preprocessor/model and displays class probabilities, tree feature importances (when available), and rule-based input thresholds.

## Setup & Usage

```bash
git clone https://github.com/shivaaa-git/student-performance-prediction-ml.git
cd student-performance-prediction-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate synthetic data (optional if data/student_data.csv already exists)
python3 src/create_dataset.py

# 2. Train and select best classifier
python3 src/train_models.py

# 3. Optional grid-search tuning
python3 src/hyperparameter_tuning.py

# 4. Launch Streamlit app
streamlit run app.py
```

## Layout

```text
├── app.py
├── requirements.txt
├── data/student_data.csv
├── models/
├── notebooks/01_eda.ipynb
└── src/
    ├── create_dataset.py
    ├── data_loader.py
    ├── feature_engineering.py
    ├── hyperparameter_tuning.py
    ├── preprocessing.py
    └── train_models.py
```

## License

MIT License. See [LICENSE](LICENSE).
