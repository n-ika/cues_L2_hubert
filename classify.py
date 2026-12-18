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
import matplotlib.pyplot as plt
import seaborn as sns
import os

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

        # Plot
        plt.figure(figsize=(12, 10), dpi=250)

        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            vmin=0,
            vmax=1
        )
        plt.xlabel("Predicted phoneme")
        plt.ylabel("Actual phoneme")
        plt.title("Confusion Matrix: {models}")

        plt.tight_layout()
        out = './figs'

        if not os.path.exists(out):
            print('making figure output path: {out}')
            os.makedirs(out)

        plt.savefig('{out}/{models}.png', dpi=300, bbox_inches='tight')

    return pd.DataFrame(rows)



def evaluate_layers_cv(X, y, speakers, n_splits=5):
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        classification_report,
        roc_auc_score,
    )


    y = np.asarray(y)
    speakers = np.asarray(speakers)
    classes = np.asarray(CLASSES)

    cv = GroupKFold(n_splits=n_splits)

    results = []
    details = {}

    # Baselines
    chance_baseline = 1 / len(classes)
    majority_baseline = pd.Series(y).value_counts(normalize=True).max()

    for layer in range(X.shape[1]):

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                max_iter=2000,
                class_weight="balanced"
            )
        )

        oof_pred = np.empty(len(y), dtype=object)
        oof_proba = np.zeros((len(y), len(classes)))

        fold_scores = []
        fold_models = []

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X[:, layer, :], y, groups=speakers)
        ):

            model = clone(clf)

            model.fit(
                X[train_idx, layer, :],
                y[train_idx]
            )

            pred = model.predict(X[test_idx, layer, :])
            proba = model.predict_proba(X[test_idx, layer, :])

            oof_pred[test_idx] = pred

            # Align probabilities to CLASSES order
            for j, cls in enumerate(model.classes_):
                class_idx = np.where(classes == cls)[0][0]
                oof_proba[test_idx, class_idx] = proba[:, j]

            fold_scores.append(
                accuracy_score(y[test_idx], pred)
            )

            fold_models.append(model)

        # Overall out-of-fold metrics
        cm = confusion_matrix(
            y, oof_pred,
            labels=classes,
            normalize="true"
        )

        if len(classes) == 2:
            auc = roc_auc_score(
                y == classes[1],
                oof_proba[:, 1]
            )
        else:
            auc = roc_auc_score(
                y,
                oof_proba,
                multi_class="ovr",
                labels=classes,
                average="macro"
            )


        results.append({
            "layer": layer,
            "acc": accuracy_score(y, oof_pred),
            "bal_acc": balanced_accuracy_score(y, oof_pred),
            "auc": auc,
            "fold_acc_mean": np.mean(fold_scores),
            "fold_acc_std": np.std(fold_scores),
            "chance_baseline": chance_baseline,
            "majority_baseline": majority_baseline,
            **{
                f"recall_{c}": cm[i, i]
                for i, c in enumerate(classes)
            }, 
            
        })

        details[layer] = {
            "fold_scores": fold_scores,
            "predictions": oof_pred,
            "predict_proba": oof_proba,
            "confusion_matrix": cm,
            "classification_report": classification_report(
                y,
                oof_pred,
                labels=classes,
                zero_division=0,
                output_dict=True
            ),
            "classes": classes,
            "models": fold_models,
        }

    return pd.DataFrame(results), details
