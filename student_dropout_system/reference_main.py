"""
THUC NGHIEM: PREDICT STUDENTS DROPOUT AND ACADEMIC SUCCESS
Hai mo hinh: MLPClassifier va DecisionTreeClassifier

Cach chay:
    python main.py --data data.csv
hoac:
    python main.py --data predict+students+dropout+and+academic+success.zip

Neu khong truyen --data, chuong trinh tu tim data.csv hoac file ZIP trong thu muc hien tai.
Ket qua duoc luu trong thu muc outputs/.
"""

import argparse
import io
import json
import os
import warnings
import zipfile
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


RANDOM_STATE = 42
TARGET_COLUMN = "Target"
EXPECTED_ROWS = 4424
EXPECTED_FEATURES = 36
CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]

warnings.filterwarnings("ignore", category=ConvergenceWarning)
sns.set_theme(style="whitegrid")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Thuc nghiem MLP va Decision Tree cho du doan tinh trang hoc tap."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Duong dan den CSV hoac ZIP chua CSV. Vi du: --data data.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs",
        help="Thu muc luu ket qua (mac dinh: outputs).",
    )
    return parser.parse_args()


def load_dataset(data_path=None):
    """Doc CSV truc tiep hoac doc CSV nam trong ZIP."""
    if data_path is None:
        candidates = [
            Path("data.csv"),
            Path("predict+students+dropout+and+academic+success.zip"),
        ]
        found = next((p for p in candidates if p.exists()), None)
        if found is None:
            raise FileNotFoundError(
                "Khong tim thay data.csv hoac file ZIP. "
                "Hay dat du lieu cung thu muc voi main.py hoac dung --data."
            )
        path = found
    else:
        path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay tep du lieu: {path}")

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as archive:
            csv_files = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            if not csv_files:
                raise ValueError("File ZIP khong chua tep CSV.")
            # Bo qua cac file CSV nam trong thu muc an/mac dinh neu co.
            csv_name = next((n for n in csv_files if Path(n).name.lower() == "data.csv"), csv_files[0])
            raw = archive.read(csv_name)
            data = pd.read_csv(io.BytesIO(raw), sep=";", encoding="utf-8-sig")
            print(f"Da doc CSV '{csv_name}' tu file ZIP.")
    else:
        # Bo du lieu goc dung dau cham phay lam ky tu phan tach.
        data = pd.read_csv(path, sep=";", encoding="utf-8-sig")
        print(f"Da doc du lieu tu: {path}")

    data.columns = [str(c).strip() for c in data.columns]
    return data


def save_table(df, path):
    df.to_csv(path, index=True, encoding="utf-8-sig")


def plot_target_distribution(y, output_dir):
    counts = y.value_counts().reindex(CLASS_ORDER)
    percentages = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index, counts.values)
    ax.set_title("Phan bo cac lop Target")
    ax.set_xlabel("Nhom ket qua hoc tap")
    ax.set_ylabel("So luong sinh vien")
    ax.bar_label(bars, labels=[f"{v:,}\n({p:.2f}%)" for v, p in zip(counts, percentages)])
    fig.tight_layout()
    fig.savefig(output_dir / "01_target_distribution.png", dpi=300)
    plt.close(fig)


def evaluate_model(name, model, X_test, y_test, output_dir):
    predictions = model.predict(X_test)

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro Precision": precision_score(y_test, predictions, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_test, predictions, average="macro", zero_division=0),
        "Macro F1-score": f1_score(y_test, predictions, average="macro", zero_division=0),
        "Weighted F1-score": f1_score(y_test, predictions, average="weighted", zero_division=0),
    }

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        output_dir / f"{name.lower().replace(' ', '_')}_classification_report.csv",
        encoding="utf-8-sig",
    )

    cm = confusion_matrix(y_test, predictions, labels=CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_ORDER,
        yticklabels=CLASS_ORDER,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {name}")
    ax.set_xlabel("Nhan du doan")
    ax.set_ylabel("Nhan thuc te")
    fig.tight_layout()
    fig.savefig(output_dir / f"{name.lower().replace(' ', '_')}_confusion_matrix.png", dpi=300)
    plt.close(fig)

    prediction_df = pd.DataFrame(
        {
            "Actual": y_test.to_numpy(),
            "Predicted": predictions,
            "Correct": y_test.to_numpy() == predictions,
        },
        index=y_test.index,
    )
    prediction_df.to_csv(
        output_dir / f"{name.lower().replace(' ', '_')}_predictions.csv",
        index_label="Original_Index",
        encoding="utf-8-sig",
    )

    return metrics, report_df, cm


def main():
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("1. DOC VA KIEM TRA DU LIEU")
    print("=" * 72)

    data = load_dataset(args.data)

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Khong tim thay cot '{TARGET_COLUMN}'. Cac cot hien co: {data.columns.tolist()}"
        )

    rows, columns = data.shape
    missing_total = int(data.isna().sum().sum())
    duplicate_total = int(data.duplicated().sum())

    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN].astype(str)

    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise TypeError(f"Cac cot dau vao khong phai dang so: {non_numeric}")

    if missing_total > 0:
        raise ValueError(
            f"Phat hien {missing_total} gia tri thieu. "
            "Chuong 3 hien mo ta bo du lieu khong co gia tri thieu; "
            "can kiem tra du lieu truoc khi tiep tuc."
        )

    if duplicate_total > 0:
        print(f"CANH BAO: Co {duplicate_total} dong trung lap. "
              "Chuong trinh khong tu y xoa de tranh thay doi du lieu goc.")

    if y.nunique() != 3:
        print(f"CANH BAO: So lop Target thuc te la {y.nunique()}, khong phai 3.")

    print(f"Kich thuoc du lieu: {rows} dong x {columns} cot")
    print(f"So dac trung dau vao: {X.shape[1]}")
    print(f"So lop: {y.nunique()}")
    print(f"So gia tri thieu: {missing_total}")
    print(f"So dong trung lap: {duplicate_total}")
    print("\nThong ke Target:")
    print(y.value_counts().reindex(CLASS_ORDER, fill_value=0))

    overview = pd.DataFrame(
        {
            "Tieu chi": [
                "Tong so ban ghi",
                "Tong so thuoc tinh",
                "So thuoc tinh dau vao",
                "So thuoc tinh muc tieu",
                "So luong lop phan loai",
                "So ban ghi bi thieu du lieu",
                "So ban ghi trung lap",
            ],
            "Ket qua": [
                rows,
                columns,
                X.shape[1],
                1,
                y.nunique(),
                missing_total,
                duplicate_total,
            ],
        }
    )

    distribution = y.value_counts().reindex(CLASS_ORDER, fill_value=0).rename("So luong").to_frame()
    distribution["Ty le (%)"] = distribution["So luong"] / len(y) * 100
    distribution.loc["Tong cong"] = [len(y), 100.0]

    save_table(overview, output_dir / "table_3_1_dataset_overview.csv")
    save_table(distribution, output_dir / "table_3_2_target_distribution.csv")
    plot_target_distribution(y, output_dir)

    print("\n" + "=" * 72)
    print("2. TACH DU LIEU VA CHIA TRAIN/TEST")
    print("=" * 72)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    split_summary = pd.DataFrame(
        {
            "Tap du lieu": ["Training Set", "Testing Set", "Tong cong"],
            "So luong ban ghi": [len(X_train), len(X_test), len(X)],
            "Ty le (%)": [
                len(X_train) / len(X) * 100,
                len(X_test) / len(X) * 100,
                100.0,
            ],
        }
    )

    class_split = pd.DataFrame(
        {
            "Training Set": y_train.value_counts().reindex(CLASS_ORDER, fill_value=0),
            "Testing Set": y_test.value_counts().reindex(CLASS_ORDER, fill_value=0),
        }
    )
    class_split.loc["Tong cong"] = [len(y_train), len(y_test)]

    save_table(split_summary, output_dir / "table_3_3a_train_test_split.csv")
    save_table(class_split, output_dir / "table_3_3b_class_split.csv")

    print(split_summary.to_string(index=False))
    print("\nPhan bo tung lop:")
    print(class_split)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("\n" + "=" * 72)
    print("3. HUAN LUYEN VA TOI UU MLP")
    print("=" * 72)

    mlp_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    random_state=RANDOM_STATE,
                    max_iter=300,
                    tol=1e-3,
                    early_stopping=False,
                ),
            ),
        ]
    )

    mlp_param_grid = {
        "mlp__hidden_layer_sizes": [(50,), (100,)],
        "mlp__activation": ["relu"],
        "mlp__solver": ["adam"],
        "mlp__alpha": [0.0001],
        "mlp__learning_rate_init": [0.001],
    }

    mlp_search = GridSearchCV(
        estimator=mlp_pipeline,
        param_grid=mlp_param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        refit=True,
        verbose=1,
        return_train_score=True,
        error_score="raise",
    )
    mlp_search.fit(X_train, y_train)
    best_mlp = mlp_search.best_estimator_

    print("MLP best CV Macro F1:", mlp_search.best_score_)
    print("MLP best params:", mlp_search.best_params_)

    pd.DataFrame(mlp_search.cv_results_).to_csv(
        output_dir / "mlp_grid_search_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    joblib.dump(best_mlp, output_dir / "best_mlp_model.joblib")

    loss_curve = best_mlp.named_steps["mlp"].loss_curve_
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(loss_curve) + 1), loss_curve)
    ax.set_title("MLP - Loss Curve")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    fig.tight_layout()
    fig.savefig(output_dir / "mlp_loss_curve.png", dpi=300)
    plt.close(fig)

    print("\n" + "=" * 72)
    print("4. HUAN LUYEN VA TOI UU DECISION TREE")
    print("=" * 72)

    tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    tree_param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 10],
        "min_samples_leaf": [1, 4],
    }

    tree_search = GridSearchCV(
        estimator=tree,
        param_grid=tree_param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        refit=True,
        verbose=1,
        return_train_score=True,
        error_score="raise",
    )
    tree_search.fit(X_train, y_train)
    best_tree = tree_search.best_estimator_

    print("Decision Tree best CV Macro F1:", tree_search.best_score_)
    print("Decision Tree best params:", tree_search.best_params_)

    pd.DataFrame(tree_search.cv_results_).to_csv(
        output_dir / "decision_tree_grid_search_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    joblib.dump(best_tree, output_dir / "best_decision_tree_model.joblib")

    # Ve cay quyet dinh gioi han do sau de hinh khong qua lon.
    fig, ax = plt.subplots(figsize=(24, 14))
    plot_tree(
        best_tree,
        feature_names=X.columns,
        class_names=best_tree.classes_,
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=7,
        ax=ax,
    )
    ax.set_title("Decision Tree (hien thi toi da 3 cap)")
    fig.tight_layout()
    fig.savefig(output_dir / "decision_tree_visualization.png", dpi=250)
    plt.close(fig)

    importance = pd.Series(
        best_tree.feature_importances_,
        index=X.columns,
        name="Feature Importance",
    ).sort_values(ascending=False)
    importance.to_csv(output_dir / "decision_tree_feature_importance.csv", encoding="utf-8-sig")

    top_importance = importance.head(15).sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    top_importance.plot(kind="barh", ax=ax)
    ax.set_title("Top 15 Feature Importance - Decision Tree")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(output_dir / "decision_tree_feature_importance.png", dpi=300)
    plt.close(fig)

    print("\n" + "=" * 72)
    print("5. DANH GIA TREN TAP TEST")
    print("=" * 72)

    mlp_metrics, mlp_report, mlp_cm = evaluate_model(
        "MLP", best_mlp, X_test, y_test, output_dir
    )
    tree_metrics, tree_report, tree_cm = evaluate_model(
        "Decision Tree", best_tree, X_test, y_test, output_dir
    )

    comparison = pd.DataFrame([mlp_metrics, tree_metrics]).set_index("Model")
    comparison.to_csv(output_dir / "table_3_6_model_comparison.csv", encoding="utf-8-sig")

    table_mlp = pd.DataFrame(
        {"Chi so": list(mlp_metrics.keys())[1:], "Gia tri": list(mlp_metrics.values())[1:]}
    )
    table_tree = pd.DataFrame(
        {"Chi so": list(tree_metrics.keys())[1:], "Gia tri": list(tree_metrics.values())[1:]}
    )
    table_mlp.to_csv(output_dir / "table_3_4_mlp_results.csv", index=False, encoding="utf-8-sig")
    table_tree.to_csv(output_dir / "table_3_5_decision_tree_results.csv", index=False, encoding="utf-8-sig")

    print("\nBang 3.4 - MLP:")
    print(table_mlp.to_string(index=False))
    print("\nBang 3.5 - Decision Tree:")
    print(table_tree.to_string(index=False))
    print("\nBang 3.6 - So sanh:")
    print(comparison)

    # Bieu do so sanh cac chi so tren cung tap kiem thu.
    metric_columns = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-score",
        "Weighted F1-score",
    ]
    ax = comparison[metric_columns].T.plot(kind="bar", figsize=(11, 6))
    ax.set_title("So sanh MLP va Decision Tree tren tap Testing")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Chi so danh gia")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "model_metrics_comparison.png", dpi=300)
    plt.close()

    # Luu cac bang vao mot file Excel de tien chen vao bao cao.
    excel_path = output_dir / "chapter3_results.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        overview.to_excel(writer, sheet_name="Bang_3_1", index=False)
        distribution.to_excel(writer, sheet_name="Bang_3_2")
        split_summary.to_excel(writer, sheet_name="Bang_3_3a", index=False)
        class_split.to_excel(writer, sheet_name="Bang_3_3b")
        table_mlp.to_excel(writer, sheet_name="Bang_3_4_MLP", index=False)
        table_tree.to_excel(writer, sheet_name="Bang_3_5_Tree", index=False)
        comparison.to_excel(writer, sheet_name="Bang_3_6_So_sanh")
        mlp_report.to_excel(writer, sheet_name="MLP_Classification")
        tree_report.to_excel(writer, sheet_name="Tree_Classification")
        importance.to_frame().to_excel(writer, sheet_name="Tree_Feature_Importance")

    metadata = {
        "dataset_shape": [int(rows), int(columns)],
        "features": int(X.shape[1]),
        "missing_values": missing_total,
        "duplicate_rows": duplicate_total,
        "random_state": RANDOM_STATE,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_order": CLASS_ORDER,
        "mlp_best_cv_macro_f1": float(mlp_search.best_score_),
        "mlp_best_params": mlp_search.best_params_,
        "tree_best_cv_macro_f1": float(tree_search.best_score_),
        "tree_best_params": tree_search.best_params_,
        "test_metrics": comparison.to_dict(orient="index"),
    }
    with open(output_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4, default=str)

    print("\n" + "=" * 72)
    print("HOAN THANH THUC NGHIEM")
    print(f"Toan bo ket qua nam trong: {output_dir.resolve()}")
    print(f"File Excel tong hop: {excel_path.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
