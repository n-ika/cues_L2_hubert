"""Step 4: one logistic regression per HuBERT layer over CLASSES
(binary for 2 classes, multinomial for 3+)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CLASSES


def train_layer_classifiers(X, y, groups, cs=(1e-3, 1e-2, 1e-1, 1.0), n_splits=5):
    """X: (n_tokens, n_layers+1, dim); y: string labels from CLASSES.
    Regularisation strength is chosen per layer by speaker-grouped CV on
    log-loss (speakers never straddle train/val). With the lbfgs solver the
    multiclass model is a true multinomial (softmax) regression."""
    models = []
    for layer in range(X.shape[1]):
        Xl = X[:, layer, :]
        folds = list(GroupKFold(n_splits=n_splits).split(Xl, y, groups))
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(
                Cs=list(cs), cv=folds, scoring="neg_log_loss",
                class_weight="balanced", max_iter=2000,
            ),
        )
        models.append(clf.fit(Xl, y))
        print(f"  trained layer {layer}")
    return models


def load_or_train(path, X, y, groups):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        models = train_layer_classifiers(X, y, groups)
        joblib.dump(models, path)
        return models


def predict_proba_by_layer(models, X):
    """-> (n_items, n_layers+1, n_classes) array, last axis in CLASSES order."""
    out = []
    for layer, m in enumerate(models):
        P = m.predict_proba(X[:, layer, :])
        order = [list(m.classes_).index(c) for c in CLASSES]
        out.append(P[:, order])
    return np.stack(out, axis=1)


def _auc(y, P):
    """Binary: AUC of P(CLASSES[1]). Multiclass: macro one-vs-rest AUC."""
    if len(CLASSES) == 2:
        return roc_auc_score(np.asarray(y) == CLASSES[1], P[:, 1])
    return roc_auc_score(y, P, multi_class="ovr", labels=CLASSES)


def evaluate_layers(models, X, y):
    P = predict_proba_by_layer(models, X)
    rows = []
    for layer in range(P.shape[1]):
        pred = np.asarray(CLASSES)[P[:, layer].argmax(axis=1)]
        cm = confusion_matrix(y, pred, labels=CLASSES, normalize="true")
        rows.append(dict(
            layer=layer,
            acc=accuracy_score(y, pred),
            bal_acc=balanced_accuracy_score(y, pred),
            auc=_auc(y, P[:, layer]),
            **{f"recall_{c}": cm[i, i] for i, c in enumerate(CLASSES)},
        ))
    return pd.DataFrame(rows)
