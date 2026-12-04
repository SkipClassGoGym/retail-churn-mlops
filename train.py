"""Train churn model: clean -> features + label -> train -> MLflow -> models/model.joblib.

Run from anywhere:  python train.py --model logreg
"""
import argparse
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset import CUTOFF, HORIZON_DAYS, build_dataset, load_clean

# ---- Paths: resolved from this file, so it works from any working directory ----
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
MLFLOW_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

RANDOM_STATE = 42


def build_pipeline(model_name: str) -> Pipeline:
    """Trả về Pipeline chưa fit. model_name: 'logreg' | 'rf'."""
    if model_name == "logreg":
        pipeline_logreg = Pipeline([("scaler", StandardScaler()),
        ("clf",LogisticRegression(class_weight="balanced", max_iter=1000))])
        return pipeline_logreg

    else:
        pipeline_rf = Pipeline([("clf", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE))])
    return pipeline_rf


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Trả về dict metrics trên tập test."""
    proba = pipeline.predict_proba(X_test)[:,1]
    pred = pipeline.predict(X_test)

    roc_au = roc_auc_score(y_test, proba)
    f1 = f1_score(y_test, pred)
    precision = precision_score(y_test, pred)
    recall = recall_score(y_test, pred)

    return {
        "roc_auc": round(roc_au, 4),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def train(X: pd.DataFrame, y: pd.Series, model_name: str):
    """Trả về (pipeline, metrics_dict)."""
    X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    pipeline = build_pipeline(model_name)
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    return pipeline, metrics


def cross_validate_auc(X: pd.DataFrame, y: pd.Series, model_name: str, n_splits: int = 5) -> dict:
    """ROC-AUC qua K-fold: trả về {"cv_roc_auc_mean": ..., "cv_roc_auc_std": ...}."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    
    scores = cross_val_score(build_pipeline(model_name), X, y, cv=cv, scoring="roc_auc")
   
    return {"cv_roc_auc_mean": round(scores.mean(), 4), "cv_roc_auc_std": round(scores.std(), 4)}




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    args = parser.parse_args()

    df = load_clean()
    X, y = build_dataset(df)
    print(f"Customers: {len(y)} | churn rate: {y.mean():.2%}")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("retail-churn")
    with mlflow.start_run(run_name=args.model):

        pipeline, metrics = train(X,y,args.model)
        print(f"[{args.model}] {metrics}")

        mlflow.log_params({
        "model": args.model,
        "cutoff": CUTOFF,
        "horizon_days": HORIZON_DAYS,
        "n_customers": len(y),
        })

        mlflow.log_params(pipeline.named_steps['clf'].get_params())
        mlflow.log_metrics(metrics)

        cv_metrics = cross_validate_auc(X, y, args.model)
        print(f"[{args.model}] CV ROC-AUC: {cv_metrics['cv_roc_auc_mean']} ± {cv_metrics['cv_roc_auc_std']}")
        mlflow.log_metrics(cv_metrics)
        mlflow.sklearn.log_model(sk_model = pipeline,
                                 name=args.model,
                                 skops_trusted_types=(["sklearn.tree._tree.Tree"]
                                                      if args.model =="rf" else None))

        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(pipeline, MODEL_PATH); print(f"Saved -> {MODEL_PATH}")

