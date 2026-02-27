import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc

def save_confusion_matrix(y_true, y_pred, outpath, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=True)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

def save_roc_curve(y_true, y_proba, outpath, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return roc_auc

def save_feature_importance(feature_names, importances, outpath, top_k=15, title="Top Feature Importances (Random Forest)"):
    idx = np.argsort(importances)[::-1][:top_k]
    names = [feature_names[i] for i in idx]
    vals = importances[idx]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(vals))[::-1], vals[::-1])
    ax.set_yticks(range(len(vals))[::-1])
    ax.set_yticklabels(names[::-1])
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

def save_class_distribution(y, outpath, title="Class Distribution"):
    classes, counts = np.unique(y, return_counts=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([str(c) for c in classes], counts)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
