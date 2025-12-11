from xgboost import XGBClassifier
import numpy as np

def train_xgb_baseline(X_train, y_train):
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss"
    )
    model.fit(X_train, y_train)
    return model

def train_csb_xgb(X_train, y_train, scale_pos_weight):
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss"
    )
    model.fit(X_train, y_train)
    return model

def optimize_threshold(y_true, prob_scores):
    thresholds = np.arange(0, 1, 0.01)
    best_t, best_f1 = 0, 0
    from sklearn.metrics import f1_score

    for t in thresholds:
        preds = (prob_scores >= t).astype(int)
        f1 = f1_score(y_true, preds)
        if f1 > best_f1:
            best_f1, best_t = f1, t

    return best_t, best_f1
