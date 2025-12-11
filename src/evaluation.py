import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import numpy as np
import pandas as pd

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray):
    """
    Plots the Confusion Matrix, highlighting the model's ability to
    correctly classify bankrupt companies (Recall).
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=['Healthy (0)', 'Bankrupt (1)'], 
        yticklabels=['Healthy (0)', 'Bankrupt (1)']
    )
    plt.title('Confusion Matrix', fontsize=16)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()
    # Save the plot for documentation
    plt.savefig('reports/confusion_matrix.png')


def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray):
    """
    Plots the Receiver Operating Characteristic (ROC) curve and calculates AUC.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title('ROC-AUC Curve', fontsize=16)
    plt.legend(loc="lower right")
    plt.show()
    plt.savefig('reports/roc_curve.png')


def plot_feature_importance(model, feature_names: list, top_n: int = 10):
    """
    Plots the top N most important features identified by the model.
    """
    importances = model.feature_importances_
    # Create Series and sort
    feature_series = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    feature_series[:top_n].sort_values(ascending=True).plot(kind='barh')
    plt.title(f'Top {top_n} Feature Importances', fontsize=16)
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.show()
    plt.savefig('reports/feature_importance.png')