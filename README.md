✅ Excellent work — the screenshot shows **everything is now clean and successfully pushed**:

```
OK: no tracked artifacts
origin  https://github.com/kengsengwang/student-scorce-project.git (fetch)
origin  https://github.com/kengsengwang/student-scorce-project.git (push)
```

That means:

* Your GitHub remote is correctly restored ✅
* Large files were removed ✅
* Repo pushed cleanly with no binary bloat ✅

Your repository is now **AIAP-ready** — congratulations 🎯👏

---

### 🎁 Final Step (Highly Recommended): Add a professional `README.md`

This will make your GitHub project look *polished and submission-ready*.
Here’s a ready-to-use version (just copy-paste into `README.md`):

---

```markdown
# 🎓 Student Score Prediction Project

**End-to-end Machine Learning pipeline** for predicting students’ final test scores using AI Singapore’s open training dataset.  
Implements full ML workflow — from data extraction, cleaning, feature engineering, and model training to evaluation and reporting.

---

## 🧩 Project Overview

This project demonstrates a complete ML pipeline, built for AIAP Technical Assessment Task 2.  
It uses `SQLite` as the data source (`score.db`) and Python scripts modularized in the `src/` folder.

The goal is to:
- Predict the final test score (`final_test`)  
- Compare multiple models (Linear Regression, Random Forest, XGBoost)  
- Automate preprocessing, training, and evaluation  

---

## 🗂️ Repository Structure

```

student-scorce-project/
│
├── src/
│   ├── data_loader.py              # Load data from SQLite database
│   ├── data_cleaning.py            # Handle missing/invalid data
│   ├── feature_engineering.py      # Feature creation and encoding
│   ├── preprocessing.py            # Pipelines for scaling and encoding
│   ├── trainers.py                 # Model training and evaluation
│   ├── main.py                     # Orchestrator script for full pipeline
│   └── **init**.py
│
├── eda.ipynb                       # Exploratory Data Analysis
├── requirements.txt                # Environment dependencies
├── run.sh                          # One-step shell script to execute pipeline
├── config.yaml                     # Configuration for paths, data, and model setup
├── LICENSE                         # MIT License
└── README.md                       # Project documentation

````

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/kengsengwang/student-scorce-project.git
cd student-scorce-project
````

### 2. Create and activate environment

```bash
conda create -n py311env python=3.11 -y
conda activate py311env
pip install -r requirements.txt
```

---

## ▶️ Run the Full Pipeline

To train and evaluate all models:

```bash
python -m src.main --config config.yaml
```

Or via the shell script:

```bash
bash run.sh
```

The results (metrics, trained models, reports) are stored automatically in the `artifacts/` folder.

---

## 📊 Sample Output (Latest Run)

| Model             | CV R² Mean | Test R² | RMSE | MAE  |
| ----------------- | ---------- | ------- | ---- | ---- |
| Random Forest     | 0.8513     | 0.8569  | 5.27 | 3.46 |
| XGBoost           | 0.8453     | 0.8404  | 5.57 | 3.97 |
| Linear Regression | 0.6160     | 0.6204  | 8.58 | 6.55 |

---

## 🧠 Key Learnings

* Building modular ML pipelines with `scikit-learn` Pipelines & ColumnTransformers
* Performing feature engineering and encoding dynamically
* Using config-driven design for reproducibility
* Managing SQLite data sources
* Handling large model artifacts with `.gitignore` and Git LFS awareness

---

## 📄 License

This project is licensed under the **MIT License** — free for educational and research purposes.

---

**Author:** [Wang Keng Seng](https://github.com/kengsengwang)

