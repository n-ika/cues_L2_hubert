"""Step 4: one logistic regression per HuBERT layer over CLASSES
(binary for 2 classes, multinomial for 3+)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")   # headless (cluster) safe
import matplotlib.pyplot as plt
import seaborn as sns
import os

from config import CLASSES, PAIRS


def make_classifier(X_layer, y, groups, cs=(1e-3, 1e-2, 1e-1, 1.0), n_splits=5, n_jobs=None):
    """The ONE classifier definition used by the pipeline and by the sanity
    check: standardise, then multinomial/binary logistic regression whose
    regularisation is chosen by speaker-grouped CV on log-loss (speakers never
    straddle train/val). Returns an unfitted sklearn Pipeline."""
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError("Need at least 2 speakers (groups) to cross-validate.")
    folds = list(GroupKFold(n_splits=min(n_splits, n_groups)).split(X_layer, y, groups))
    return make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(
            Cs=list(cs), cv=folds, scoring="neg_log_loss",
            class_weight="balanced", max_iter=2000, n_jobs=n_jobs,
        ),
    )


def train_layer_classifiers(X, y, groups, cs=(1e-3, 1e-2, 1e-1, 1.0), n_splits=5, n_jobs=None):
    """X: (n_tokens, n_layers+1, dim); y: string labels from CLASSES.
    With the lbfgs solver the multiclass model is a true multinomial (softmax)
    regression."""
    y, groups = np.asarray(y), np.asarray(groups)
    models = []
    for layer in range(X.shape[1]):
        Xl = X[:, layer, :]
        clf = make_classifier(Xl, y, groups, cs, n_splits, n_jobs)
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


def check_classifiers(models, classes):
    """Guard for reused classifiers: one fitted model per layer, same class set."""
    if not len(models):
        raise ValueError("no classifiers in the file")
    for k, m in enumerate(models):
        if sorted(map(str, m.classes_)) != sorted(classes):
            raise ValueError(f"layer {k} classifier has classes {list(m.classes_)}, expected "
                             f"{classes}: the file was trained with another preset")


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


def pairwise_auc(y, P, classes=None, pairs=None):
    """Held-out AUC of each category PAIR, from the layer's class probabilities.

    For pair (reference, modelled), keep only the tokens whose true class is one of the
    two and score them with p_modelled / (p_reference + p_modelled): the same quantity the
    stimulus GLM models for that pair. 0.5 = the layer cannot tell the two apart, 1 = it
    always can. The third class does not enter, so for_len measures lenis vs fortis only,
    whatever happens with aspirated tokens. Returns {"auc_<pair>": value}.
    P: (n_tokens, n_classes), columns in `classes` order (default config.CLASSES)."""
    classes = list(CLASSES if classes is None else classes)
    pairs = PAIRS if pairs is None else pairs
    y = np.asarray(y)
    out = {}
    for name, (ref, mod) in pairs.items():
        keep = np.isin(y, [ref, mod])
        out[f"auc_{name}"] = np.nan
        if keep.sum() == 0 or len(set(y[keep])) < 2:
            continue
        pr, pm = P[keep, classes.index(ref)], P[keep, classes.index(mod)]
        mass = pr + pm
        score = np.divide(pm, mass, out=np.full_like(mass, 0.5), where=mass > 0)
        out[f"auc_{name}"] = roc_auc_score(y[keep] == mod, score)
    return out


def evaluate_layers(models, X, y, fig_dir=None):
    """Held-out metrics per layer. If fig_dir is given, also saves one
    confusion matrix per layer as <fig_dir>/cm_layer<k>.png."""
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
            **pairwise_auc(y, P[:, layer]),
            **{f"recall_{c}": cm[i, i] for i, c in enumerate(CLASSES)},
        ))

        if fig_dir is not None:
            os.makedirs(fig_dir, exist_ok=True)
            fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
            sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                        xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
            ax.set_xlabel("Predicted phoneme")
            ax.set_ylabel("Actual phoneme")
            ax.set_title(f"Confusion matrix, layer {layer}")
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, f"cm_layer{layer}.png"), bbox_inches="tight")
            plt.close(fig)

    return pd.DataFrame(rows)


def evaluate_layers_cv(X, y, speakers, n_splits=5, n_jobs=None):
    """Speaker-held-out evaluation of the pipeline's training procedure.

    For each layer and each outer fold (whole speakers held out), the SAME
    classifier the pipeline trains (make_classifier: standardise + logistic
    regression with C chosen by inner speaker-grouped CV) is fitted on the
    other speakers and scored on the held-out ones. Pooling the held-out
    predictions gives the numbers comparable to TIMIT's TRAIN->TEST accuracy.
    (A fixed C was used before, which evaluated a different model.)
    Cost: about n_splits x the training time of run_pipeline.py."""
    from sklearn.metrics import classification_report

    y = np.asarray(y)
    speakers = np.asarray(speakers)
    classes = np.asarray(CLASSES)

    n_groups = len(np.unique(speakers))
    cv = GroupKFold(n_splits=min(n_splits, n_groups))

    results = []
    details = {}

    chance_baseline = 1 / len(classes)
    majority_baseline = pd.Series(y).value_counts(normalize=True).max()

    for layer in range(X.shape[1]):
        Xl = X[:, layer, :]
        oof_pred = np.empty(len(y), dtype=object)
        oof_proba = np.zeros((len(y), len(classes)))
        fold_scores = []

        for train_idx, test_idx in cv.split(Xl, y, groups=speakers):
            model = make_classifier(Xl[train_idx], y[train_idx], speakers[train_idx],
                                    n_splits=n_splits, n_jobs=n_jobs)
            model.fit(Xl[train_idx], y[train_idx])

            pred = model.predict(Xl[test_idx])
            proba = model.predict_proba(Xl[test_idx])
            oof_pred[test_idx] = pred
            for j, cls in enumerate(model.classes_):
                oof_proba[test_idx, np.where(classes == cls)[0][0]] = proba[:, j]
            fold_scores.append(accuracy_score(y[test_idx], pred))

        cm = confusion_matrix(y, oof_pred, labels=classes, normalize="true")

        if len(classes) == 2:
            auc = roc_auc_score(y == classes[1], oof_proba[:, 1])
        else:
            auc = roc_auc_score(y, oof_proba, multi_class="ovr", labels=classes, average="macro")

        results.append({
            "layer": layer,
            "acc": accuracy_score(y, oof_pred),
            "bal_acc": balanced_accuracy_score(y, oof_pred),
            "auc": auc,
            **pairwise_auc(y, oof_proba, list(classes)),
            "fold_acc_mean": np.mean(fold_scores),
            "fold_acc_std": np.std(fold_scores),
            "chance_baseline": chance_baseline,
            "majority_baseline": majority_baseline,
            **{f"recall_{c}": cm[i, i] for i, c in enumerate(classes)},
        })
        details[layer] = {
            "fold_scores": fold_scores,
            "predictions": oof_pred,
            "predict_proba": oof_proba,
            "confusion_matrix": cm,
            "classification_report": classification_report(
                y, oof_pred, labels=classes, zero_division=0, output_dict=True),
            "classes": classes,
        }
        print(f"  layer {layer}: acc={results[-1]['acc']:.3f} bal_acc={results[-1]['bal_acc']:.3f}")

    return pd.DataFrame(results), details


def vowel_only_baseline(vowels, y, speakers=None, test_vowels=None, test_y=None, n_splits=5):
    """Balanced accuracy of predicting the class from the FOLLOWING VOWEL ALONE.

    The vowel is part of every token's 40 ms window and is unevenly distributed
    over the classes (lexical skew), so some of a layer's accuracy can come from
    the vowel, not from the laryngeal cue. This is the reference line: a layer
    must clearly beat it before its weights say anything about the stop.

    Held out like the real classifiers: pass test_* for a fixed split (TIMIT),
    or speakers for speaker-grouped CV (Seoul). No data are dropped or reweighted
    beyond class_weight='balanced'."""
    from sklearn.preprocessing import OneHotEncoder

    vowels = np.asarray(vowels).reshape(-1, 1)
    y = np.asarray(y)

    def _fit_predict(v_tr, y_tr, v_te):
        clf = make_pipeline(
            OneHotEncoder(handle_unknown="ignore"),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        )
        return clf.fit(v_tr, y_tr).predict(v_te)

    if test_vowels is not None:
        pred = _fit_predict(vowels, y, np.asarray(test_vowels).reshape(-1, 1))
        return balanced_accuracy_score(np.asarray(test_y), pred)

    speakers = np.asarray(speakers)
    pred = np.empty(len(y), dtype=object)
    cv = GroupKFold(n_splits=min(n_splits, len(np.unique(speakers))))
    for tr, te in cv.split(vowels, y, groups=speakers):
        pred[te] = _fit_predict(vowels[tr], y[tr], vowels[te])
    return balanced_accuracy_score(y, pred)
