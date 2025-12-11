from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, precision_recall_curve
)

def compute_all_metrics(y_true, y_pred, prob_scores):
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc_pr = precision_recall_curve(y_true, prob_scores)
    roc_auc = roc_auc_score(y_true, prob_scores)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc
    }
