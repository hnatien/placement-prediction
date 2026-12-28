"""Tạo hình (nhãn tiếng Anh) và in các số liệu dùng trong report.

Dùng cùng dữ liệu, cách chia, mô hình và lưới tham số như notebook. Bổ sung
hai phần notebook chưa có: đánh giá trên train set ("seen data") và phân tích
lỗi trên test set.

Chạy từ thư mục gốc:  .venv/Scripts/python -m src.report_figures
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import data_utils as du

OUT_DIR = du.FIGURES_DIR / "report"
SCORING = ["accuracy", "precision", "recall", "f1"]
FEATURES = du.NUMERIC_COLS + du.BINARY_COLS
CLASS_ORDER = ["NotPlaced", "Placed"]
PALETTE = {"NotPlaced": "#E76F51", "Placed": "#2A9D8F"}


def save(name: str) -> None:
    plt.savefig(OUT_DIR / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close()


def all_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def eda_figures(train_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    labels = {
        "CGPA": "CGPA (out of 10)",
        "HSC_Marks": "HSC marks (%)",
        "AptitudeTestScore": "Aptitude test score",
    }
    for ax, (col, label) in zip(axes, labels.items()):
        sns.histplot(data=train_df, x=col, hue=du.TARGET, hue_order=CLASS_ORDER,
                     palette=PALETTE, bins=20, ax=ax, legend=ax is axes[0])
        ax.set(title=label.split(" (")[0], xlabel=label, ylabel="Number of students")
    # Chú thích chung dưới hình để không che cột
    handles = axes[0].get_legend().legend_handles
    axes[0].get_legend().remove()
    fig.legend(handles, CLASS_ORDER, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=2, frameon=False)
    plt.tight_layout()
    save("fig1_distributions")

    corr = (du.encode(train_df.drop(columns=du.ID_COL)).corr(method="spearman")[du.TARGET]
            .drop(du.TARGET).sort_values())
    _, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(corr.index, corr.values, color=PALETTE["Placed"])
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=3)
    ax.set(title="Link between each feature and being placed",
           xlabel="Spearman correlation with Placed", xlim=(0, 0.65))
    save("fig2_correlation")


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    sns.set_theme(style="whitegrid")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = du.load_raw()
    train_df, test_df = du.split_train_test(df)
    eda_figures(train_df)

    # Hồ sơ trong test set trùng hoàn toàn với một hồ sơ trong train set
    cols = [c for c in df.columns if c != du.ID_COL]
    seen = set(map(tuple, train_df[cols].values))
    print("Test rows also in train:", sum(tuple(r) in seen for r in test_df[cols].values))

    train, test = du.encode(train_df), du.encode(test_df)
    X_train, y_train = train[FEATURES], train[du.TARGET]
    X_test, y_test = test[FEATURES], test[du.TARGET]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=du.RANDOM_STATE)
    models = {
        "Logistic Regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            {"logisticregression__C": [0.01, 0.1, 1, 10]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=du.RANDOM_STATE),
            {"max_depth": [2, 3, 5, 7, 10, None], "min_samples_leaf": [1, 10, 50]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=du.RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [100, 300], "max_depth": [3, 5, 10, None]},
        ),
    }

    rows, tuned = [], {}
    for name, (model, grid) in models.items():
        search = GridSearchCV(model, grid, cv=cv, scoring="f1").fit(X_train, y_train)
        tuned[name] = search.best_estimator_
        print(name, search.best_params_)
        for version, est in [("Default", model), ("Tuned", search.best_estimator_)]:
            scores = cross_validate(est, X_train, y_train, cv=cv, scoring=SCORING)
            est.fit(X_train, y_train)
            rows.append({"model": name, "version": version, "data": "Training (seen)",
                         **all_metrics(y_train, est.predict(X_train))})
            rows.append({"model": name, "version": version, "data": "Cross-validation (unseen)",
                         **{m: scores[f"test_{m}"].mean() for m in SCORING}})
    results = pd.DataFrame(rows)
    print(results.round(3).to_string())

    # Train và cross-validation, trước và sau khi tinh chỉnh
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, version in zip(axes, ["Default", "Tuned"]):
        sns.barplot(data=results[results["version"] == version], x="model", y="f1", hue="data",
                    palette=["#B8C4CE", "#2A6F97"], ax=ax)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=10)
        ax.set(title=f"{version} settings", xlabel="", ylabel="F1 (Placed)", ylim=(0, 1.12))
        ax.get_legend().remove()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)
    plt.tight_layout()
    save("fig3_seen_vs_cv")

    # So sánh 3 mô hình đã tinh chỉnh trên cả 4 metric
    cv_tuned = results[(results["version"] == "Tuned") & results["data"].str.startswith("Cross")]
    long = cv_tuned.melt(id_vars="model", value_vars=SCORING, var_name="metric")
    long["metric"] = long["metric"].str.capitalize()
    _, ax = plt.subplots(figsize=(9, 3.6))
    sns.barplot(data=long, x="metric", y="value", hue="model",
                palette=["#2A9D8F", "#E9C46A", "#7A6FA8"], ax=ax)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set(title="Tuned models compared (5-fold cross-validation)", xlabel="", ylabel="Score",
           ylim=(0, 1))
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    save("fig4_model_comparison")

    # Đánh giá cuối trên test set
    final = tuned["Logistic Regression"]
    y_pred = final.predict(X_test)
    print("TEST", {k: round(v, 3) for k, v in all_metrics(y_test, y_pred).items()})
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=CLASS_ORDER,
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.grid(False)
    ax.set(title="Confusion matrix (test set)", xlabel="Predicted", ylabel="Actual")
    save("fig5_confusion_matrix")

    coefs = pd.Series(final.named_steps["logisticregression"].coef_[0], index=FEATURES).sort_values()
    print(coefs.round(3).to_string())
    _, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(coefs.index, coefs.values, color=PALETTE["Placed"])
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=3)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set(title="Logistic Regression weights", xlabel="Weight (standardised features)",
           xlim=(-0.1, coefs.max() * 1.2))
    save("fig6_weights")

    # Phân tích lỗi
    groups = np.select(
        [(y_test == 1) & (y_pred == 1), (y_test == 0) & (y_pred == 0), (y_test == 0) & (y_pred == 1)],
        ["Correct: Placed", "Correct: NotPlaced", "False positive"], default="False negative")
    key = ["AptitudeTestScore", "PlacementTraining", "ExtracurricularActivities", "CGPA"]
    table = X_test[key].groupby(groups).mean().round(2)
    table.insert(0, "n", pd.Series(groups).value_counts())
    print(table.to_string())


if __name__ == "__main__":
    main()
