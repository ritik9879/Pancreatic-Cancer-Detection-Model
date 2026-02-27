# 🧠 Pancreatic Cancer Detection Model (Survival Prediction)

Machine Learning–based project to predict **pancreatic cancer patient survival outcomes** using **Random Forest** and **Logistic Regression**.

> ✅ Repo includes: end-to-end code + evaluation + graphs + sample dataset + saved results.

---

## 📌 Highlights
- **Models:** Random Forest, Logistic Regression  
- **Dataset:** 7,400+ records (project report) + a small **sample dataset** included for demo run  
- **Pipeline:** preprocessing → scaling/encoding → training → evaluation  
- **Metrics:** accuracy, confusion matrix, classification report, ROC-AUC  
- **Outputs:** graphs saved in `results/figures/`

---

## 🛠️ Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib

---

## 📁 Project Structure
```
pancreatic_cancer_detection_repo/
├── src/
│   ├── train_model.py          # training + evaluation + graphs
│   └── plots.py                # plotting helpers
├── data/
│   └── sample_pancreatic_dataset.csv  # demo dataset (toy)
├── results/
│   ├── metrics.json
│   ├── rf_classification_report.txt
│   ├── lr_classification_report.txt
│   ├── models/
│   └── figures/
├── docs_report.pdf             # mini project report (optional)
├── requirements.txt
└── README.md
```

---

## ▶️ Run (Demo)
```bash
pip install -r requirements.txt
python src/train_model.py --data data/sample_pancreatic_dataset.csv --outdir results
```

### ✅ What you get after running
- `results/metrics.json` (accuracy + ROC-AUC + reports)
- `results/figures/`:
  - confusion_matrix_rf.png
  - confusion_matrix_lr.png
  - roc_curve_rf.png
  - roc_curve_lr.png
  - feature_importance_rf.png
  - class_distribution.png
- `results/models/` saved pipelines (`.joblib`)

---

## 📊 Example Graphs (Saved in Repo)
After running, open images from:
- `results/figures/confusion_matrix_rf.png`
- `results/figures/roc_curve_rf.png`
- `results/figures/feature_importance_rf.png`

---

## 🧾 Notes
- The included `sample_pancreatic_dataset.csv` is only for demo/testing the pipeline.
- Replace it with your real dataset (same target column name: **Survival_Status**) for final results.

---

## 👨‍💻 Author
**Ritik Raj**
