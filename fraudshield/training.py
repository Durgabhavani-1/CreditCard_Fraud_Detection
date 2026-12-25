"""Leakage-aware model comparison, threshold tuning, final holdout evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score, confusion_matrix, precision_recall_curve,
    roc_curve, classification_report)
from .schema import FEATURES, prepare_training, read_csv
from .demo import make_demo

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "artifacts" / "fraudshield.joblib"

def candidates():
    return {
        "Logistic Regression": Pipeline([("scale", StandardScaler()), ("classifier",
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED))]),
        "SVM": Pipeline([("scale", StandardScaler()), ("classifier",
            SVC(probability=True, class_weight="balanced", random_state=SEED))]),
        "Random Forest": Pipeline([("classifier", RandomForestClassifier(n_estimators=100,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=2))]),
    }

def split_data(x, y):
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=.30, random_state=SEED, stratify=y)
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=.50, random_state=SEED, stratify=y_temp)
    return x_train, x_val, x_test, y_train, y_val, y_test

def scores(model, x):
    return model.predict_proba(x)[:, list(model.classes_).index(1)]

def choose_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])

def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }

def curve_points(y,p):
    fpr,tpr,_ = roc_curve(y,p)
    precision,recall,_ = precision_recall_curve(y,p)
    def thin(a,b):
        ix = np.linspace(0,len(a)-1,min(len(a),400),dtype=int)
        return {"x": a[ix].tolist(), "y": b[ix].tolist()}
    return {"roc":thin(fpr,tpr), "pr":thin(recall,precision)}

def train(frame, source="synthetic_demo", svm_limit=20000):
    x,y,quality = prepare_training(frame)
    xt,xv,xs,yt,yv,ys = split_data(x,y)
    models, comparison = candidates(), {}
    for name, model in models.items():
        fit_x,fit_y = xt,yt
        if name == "SVM" and len(xt) > svm_limit:
            fit_x,_,fit_y,_ = train_test_split(xt,yt,train_size=svm_limit,
                stratify=yt,random_state=SEED)
            if fit_y.nunique() != 2:
                raise ValueError("SVM capped sample has one class; increase --svm-limit.")
        model.fit(fit_x,fit_y)
        p = scores(model,xv)
        t = choose_threshold(yv,p)
        comparison[name] = {**metrics(yv,p,t),"threshold":t,"training_rows":len(fit_x)}
    best = max(comparison,key=lambda name: comparison[name]["average_precision"])
    model, threshold = models[best], comparison[best]["threshold"]
    # Test set is touched only now, after model and threshold are locked.
    p = scores(model,xs)
    report = {
        "source":source, "model":best, "threshold":threshold, "seed":SEED,
        "created_at":datetime.now(timezone.utc).isoformat(),
        "sklearn_version":sklearn.__version__, "quality":quality,
        "splits":{k:{"rows":len(v), "fraud":int(v.sum())}
                  for k,v in [("train",yt),("validation",yv),("test",ys)]},
        "validation":comparison, "test":metrics(ys,p,threshold),
        "curves":curve_points(ys,p),
        "classification_report":classification_report(ys,(p>=threshold).astype(int),
            labels=[0,1],target_names=["Legitimate","Fraud"],output_dict=True,zero_division=0),
    }
    return {"schema_version":1,"features":FEATURES,"model":model,"report":report}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data",type=Path,help="CSV with V1..V28, Amount, Class")
    group.add_argument("--demo",action="store_true",help="Train on synthetic data only")
    parser.add_argument("--output",type=Path,default=DEFAULT_ARTIFACT)
    parser.add_argument("--svm-limit",type=int,default=20000)
    args = parser.parse_args()
    if args.svm_limit < 100:
        parser.error("--svm-limit must be at least 100")
    try:
        data = make_demo() if args.demo else read_csv(args.data)
        bundle = train(data, "synthetic_demo" if args.demo else "user_csv", args.svm_limit)
        if args.data:
            with args.data.open("rb") as handle:
                bundle["report"]["dataset_sha256"] = hashlib.file_digest(handle,"sha256").hexdigest()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        tmp = args.output.with_suffix(".tmp")
        joblib.dump(bundle,tmp,compress=3)
        tmp.replace(args.output)
        report_path = args.output.with_suffix(".metrics.json")
        report_path.write_text(json.dumps(bundle["report"],indent=2),encoding="utf-8")
        print(json.dumps({k:bundle["report"][k] for k in ["source","model","threshold","splits","test"]},indent=2))
        print(f"Saved {args.output} and {report_path}")
    except (ValueError,OSError) as exc:
        parser.exit(1,f"Training failed: {exc}\n")

if __name__ == "__main__":
    main()
