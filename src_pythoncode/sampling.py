from imblearn.over_sampling import SMOTE

def apply_smote(X_train, y_train):
    sm = SMOTE(random_state=42)
    return sm.fit_resample(X_train, y_train)

def compute_class_weight(y_train):
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    return neg / pos
