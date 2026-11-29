"""
train.py
--------
Trains and compares four multi-class classifiers (Normal / DoS / Probe / R2L) on
data/connections.csv, saves the best model, metrics (results/metrics.json) and figures.

Run:  python src/train.py
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 42

CAT = ["protocol_type", "service", "flag"]
NUM = ["duration", "src_bytes", "dst_bytes", "count", "srv_count", "serror_rate", "rerror_rate",
       "same_srv_rate", "diff_srv_rate", "dst_host_count", "dst_host_srv_count", "logged_in",
       "failed_logins", "hot", "num_compromised", "root_shell", "wrong_fragment"]
FEATURES = CAT + NUM
LABELS = ["Normal", "DoS", "Probe", "R2L"]
CLASS_COLORS = {"Normal": "#0072B2", "DoS": "#D55E00", "Probe": "#009E73", "R2L": "#E69F00"}
C_MAIN = "#2a6fb0"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555", "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 130})


def prep(scale):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                              ("num", num, NUM)], verbose_feature_names_out=False)


def main():
    df = pd.read_csv(ROOT / "data" / "connections.csv")
    X, y = df[FEATURES], df["attack_class"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    models = {
        "Logistic Regression": Pipeline([("prep", prep(True)), ("clf", LogisticRegression(
            max_iter=3000, class_weight="balanced"))]),
        "Decision Tree": Pipeline([("prep", prep(False)), ("clf", DecisionTreeClassifier(
            max_depth=10, class_weight="balanced", random_state=SEED))]),
        "Random Forest": Pipeline([("prep", prep(False)), ("clf", RandomForestClassifier(
            n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=SEED))]),
        "Gradient Boosting": Pipeline([("prep", prep(False)), ("clf", GradientBoostingClassifier(
            random_state=SEED))]),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted, preds = {}, {}, {}
    for name, model in models.items():
        cv_f1 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="f1_macro")
        model.fit(X_tr, y_tr)
        p = model.predict(X_te)
        results[name] = {
            "accuracy": accuracy_score(y_te, p),
            "macro_precision": precision_score(y_te, p, average="macro"),
            "macro_recall": recall_score(y_te, p, average="macro"),
            "macro_f1": f1_score(y_te, p, average="macro"),
            "weighted_f1": f1_score(y_te, p, average="weighted"),
            "cv_macro_f1_mean": float(cv_f1.mean()), "cv_macro_f1_std": float(cv_f1.std()),
        }
        fitted[name], preds[name] = model, p
        r = results[name]
        print(f"{name:20s} acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} "
              f"cv={r['cv_macro_f1_mean']:.4f}+-{r['cv_macro_f1_std']:.4f}")

    best = max(results, key=lambda k: results[k]["macro_f1"])
    best_model, pred = fitted[best], preds[best]
    print("\nBest model:", best)
    joblib.dump({"model": best_model, "features": FEATURES, "labels": LABELS, "name": best},
                ROOT / "models" / "best_model.joblib")

    cm = confusion_matrix(y_te, pred, labels=LABELS)
    rep = classification_report(y_te, pred, labels=LABELS, output_dict=True, zero_division=0)
    (RES / "classification_report.txt").write_text(
        classification_report(y_te, pred, labels=LABELS, digits=3, zero_division=0))

    # binary view: attack (any class) vs normal  -> detection rate and false-alarm rate
    t_att, p_att = (y_te != "Normal").values, (pred != "Normal")
    tp, fn = int((t_att & p_att).sum()), int((t_att & ~p_att).sum())
    fp, tn = int((~t_att & p_att).sum()), int((~t_att & ~p_att).sum())
    binary = {"detection_rate": tp / (tp + fn), "false_alarm_rate": fp / (fp + tn),
              "TP": tp, "FN": fn, "FP": fp, "TN": tn}

    wrong = X_te.copy()
    wrong["true"], wrong["pred"] = y_te.values, pred
    wrong = wrong[wrong.true != wrong.pred]
    wrong.to_csv(RES / "misclassified_examples.csv", index=False)

    summary = {
        "dataset": {"total": int(len(df)), "n_features": len(FEATURES), "classes": LABELS,
                    "class_counts": {k: int(v) for k, v in y.value_counts().items()},
                    "train_size": int(len(y_tr)), "test_size": int(len(y_te))},
        "models": results, "best_model": best, "labels": LABELS,
        "confusion_matrix": cm.tolist(),
        "per_class": {k: {m: float(rep[k][m]) for m in ["precision", "recall", "f1-score", "support"]}
                      for k in LABELS},
        "binary": binary, "misclassified_count": int(len(wrong)),
    }
    (RES / "metrics.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(results).T.round(4).to_csv(RES / "model_comparison.csv")

    # ---------------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    counts = [int((y == c).sum()) for c in LABELS]
    ax.bar(LABELS, counts, color=[CLASS_COLORS[c] for c in LABELS], width=0.55)
    for i, c in enumerate(counts):
        ax.text(i, c + 50, str(c), ha="center", fontsize=9)
    ax.set_ylabel("Number of connections"); ax.set_title("Dataset class distribution", loc="left")
    ax.grid(axis="x", visible=False); fig.tight_layout()
    fig.savefig(RES / "01_class_distribution.png"); plt.close(fig)

    order = sorted(results, key=lambda n: results[n]["macro_f1"])
    lo = max(0.0, min(results[n]["macro_f1"] for n in order) - 0.05)
    fig, ax = plt.subplots(figsize=(6.0, 3.0)); yp = np.arange(len(order))
    ax.hlines(yp, lo, [results[n]["macro_f1"] for n in order], color="#c9ced6", lw=1.5)
    ax.scatter([results[n]["macro_f1"] for n in order], yp, s=70, color=C_MAIN, zorder=3)
    for yy, n in zip(yp, order):
        ax.text(results[n]["macro_f1"] + 0.003, yy, f"{results[n]['macro_f1']:.3f}", va="center", fontsize=9)
    ax.set_yticks(yp); ax.set_yticklabels(order)
    ax.set_xlim(lo, 1.0); ax.set_xlabel(f"Macro F1-score on the test set (axis starts at {lo:.2f})")
    ax.set_title("Model comparison", loc="left"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(RES / "02_model_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.grid(False); ax.set_title(f"Confusion matrix - {best}", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(RES / "03_confusion_matrix.png"); plt.close(fig)

    imp_pipe = best_model if hasattr(best_model.named_steps["clf"], "feature_importances_") else fitted["Random Forest"]
    names = imp_pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(imp_pipe.named_steps["clf"].feature_importances_, index=names).sort_values()
    top = imp.tail(12)
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.barh(top.index, top.values, color=C_MAIN, height=0.6)
    ax.set_xlabel("Importance"); ax.set_title("Top 12 features", loc="left")
    ax.grid(axis="y", visible=False); fig.tight_layout()
    fig.savefig(RES / "04_feature_importance.png"); plt.close(fig)
    imp.sort_values(ascending=False).head(12).round(4).to_csv(RES / "feature_importance_top12.csv")

    print("\nBinary detection rate: %.4f   false-alarm rate: %.4f" %
          (binary["detection_rate"], binary["false_alarm_rate"]))
    print(classification_report(y_te, pred, labels=LABELS, digits=3, zero_division=0))
    print("Misclassified:", len(wrong), "of", len(y_te))


if __name__ == "__main__":
    main()
