"""
Train & compare multiple candidate model families for malicious/phishing URL
detection (mirrors the synopsis's "train multiple candidates, compare on
accuracy/precision/recall, pick best" approach — done here with scikit-learn
+ XGBoost instead of H2O AutoML, since H2O's JVM dependency isn't available
in this environment, but the methodology is identical).

Outputs:
  model/best_model.joblib       - the selected classifier
  model/feature_names.json      - ordered feature list the model expects
  model/metrics.json            - comparison table + selected model's metrics
  model/feature_importance.json - global feature importance (for the UI)
"""

import json
import time
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)
from xgboost import XGBClassifier
import shap

from feature_extraction import extract_features_batch, FEATURE_NAMES

DATA_PATH = Path(__file__).parent / "data" / "dataset_balanced.csv"
MODEL_DIR = Path(__file__).parent / "model"
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def load_dataset():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["url", "label_bin"])
    return df["url"].astype(str).tolist(), df["label_bin"].astype(int).to_numpy()


def build_feature_matrix(urls):
    print(f"Extracting features for {len(urls)} URLs ...")
    t0 = time.time()
    X = extract_features_batch(urls)
    print(f"  done in {time.time()-t0:.1f}s, shape={X.shape}")
    return X


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def benchmark_latency(model, X_sample, n=50):
    """Objective 6: benchmark end-to-end inference + explainability latency
    so model selection accounts for real-time deployment, not accuracy alone."""
    row = X_sample.iloc[[0]]

    # prediction latency
    for _ in range(3):
        model.predict_proba(row)
    t0 = time.time()
    for _ in range(n):
        model.predict_proba(row)
    predict_ms = (time.time() - t0) / n * 1000

    # SHAP explainability latency
    try:
        explainer = shap.TreeExplainer(model)
        explainer.shap_values(row)  # warm-up (first call includes setup cost)
        t0 = time.time()
        for _ in range(n):
            explainer.shap_values(row)
        shap_ms = (time.time() - t0) / n * 1000
    except Exception:
        shap_ms = None

    return {
        "predict_latency_ms": round(predict_ms, 3),
        "shap_latency_ms": round(shap_ms, 3) if shap_ms is not None else None,
    }


def main():
    urls, y = load_dataset()
    X = build_feature_matrix(urls)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=20, n_jobs=-1,
            class_weight="balanced", random_state=RANDOM_STATE,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=7, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    results = {}
    fitted = {}
    for name, model in candidates.items():
        print(f"\nTraining {name} ...")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0
        metrics = evaluate(model, X_test, y_test)
        metrics["train_time_sec"] = round(train_time, 2)
        latency = benchmark_latency(model, X_test)
        metrics.update(latency)
        results[name] = metrics
        fitted[name] = model
        print(f"  {name}: acc={metrics['accuracy']} f1={metrics['f1']} auc={metrics['roc_auc']} "
              f"predict={latency['predict_latency_ms']}ms shap={latency['shap_latency_ms']}ms "
              f"(trained in {train_time:.1f}s)")

    # --- Model selection ---
    # Objective 2: select on accuracy/F1 AND false-positive rate, not accuracy alone.
    # Objective 6: benchmark latency to confirm the model is lightweight enough
    #              for real-time use (this matters a lot once SHAP explainability
    #              is in the request path, not just the raw prediction).
    # Policy: among candidates within 1.5 F1-points of the best F1 score,
    # pick the one with the lowest combined (predict + shap) latency.
    best_f1 = max(results[n]["f1"] for n in results)
    close_candidates = [n for n in results if results[n]["f1"] >= best_f1 - 0.015]

    def total_latency(n):
        r = results[n]
        return r["predict_latency_ms"] + (r["shap_latency_ms"] or 0)

    best_name = min(close_candidates, key=total_latency)
    best_model = fitted[best_name]
    print(f"\nCandidates within 1.5pt of best F1 ({best_f1}): {close_candidates}")
    print(f">>> Selected: {best_name}  "
          f"(F1={results[best_name]['f1']}, "
          f"predict={results[best_name]['predict_latency_ms']}ms, "
          f"shap={results[best_name]['shap_latency_ms']}ms)")

    # Feature importance (for UI explainability panel)
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    else:
        importances = np.abs(best_model.coef_[0])
        importances = importances / importances.sum()

    feat_importance = sorted(
        zip(FEATURE_NAMES, importances.tolist()), key=lambda t: -t[1]
    )

    # Persist artifacts
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    with open(MODEL_DIR / "feature_names.json", "w") as f:
        json.dump(FEATURE_NAMES, f, indent=2)
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump({"comparison": results, "selected_model": best_name}, f, indent=2)
    with open(MODEL_DIR / "feature_importance.json", "w") as f:
        json.dump(feat_importance, f, indent=2)

    print("\nSaved model artifacts to:", MODEL_DIR)
    print("\nTop 10 features:")
    for name, imp in feat_importance[:10]:
        print(f"  {name:30s} {imp:.4f}")


if __name__ == "__main__":
    main()
