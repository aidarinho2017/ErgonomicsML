"""Train, compare and select lifting-pattern classifiers without participant leakage."""

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from features import FEATURE_NAMES
from model import PostureNet


def metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": precision,
            "recall": recall, "f1": f1}


def grouped_split(indices, labels, groups, test_size, seed):
    for offset in range(100):
        splitter = GroupShuffleSplit(1, test_size=test_size, random_state=seed + offset)
        left, right = next(splitter.split(indices, labels, groups))
        if len(np.unique(labels[left])) == 2 and len(np.unique(labels[right])) == 2:
            return indices[left], indices[right]
    raise RuntimeError("Could not make group-disjoint splits containing both classes")


def train_neural(X, y, seed=42, epochs=300):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(X)
    x = torch.tensor(scaler.transform(X), dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PostureNet(X.shape[1]).to(device)
    positives = max(1, int(y.sum()))
    weight = torch.tensor([(len(y) - positives) / positives], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    x, target = x.to(device), target.to(device)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x), target)
        loss.backward()
        optimizer.step()
    return model.cpu().eval(), scaler


def neural_probability(model, scaler, X):
    with torch.no_grad():
        tensor = torch.tensor(scaler.transform(X), dtype=torch.float32)
        return torch.sigmoid(model(tensor)).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/safelift_features.csv"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    frame = pd.read_csv(args.data)
    missing = set(FEATURE_NAMES + ["label", "participant_id"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    X = frame[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = frame["label"].to_numpy(dtype=np.int64)
    groups = frame["participant_id"].astype(str).to_numpy()
    all_indices = np.arange(len(frame))
    train_val, test = grouped_split(all_indices, y, groups, 0.2, args.seed)
    train_local, val_local = grouped_split(
        np.arange(len(train_val)), y[train_val], groups[train_val], 0.25, args.seed + 100
    )
    train, val = train_val[train_local], train_val[val_local]

    candidates = {
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced", random_state=args.seed
        ),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000,
                                                  random_state=args.seed)
        ),
    }
    rows = []
    for name, estimator in candidates.items():
        estimator.fit(X[train], y[train])
        rows.append({"model": name, "split": "validation",
                     **metrics(y[val], estimator.predict(X[val]))})

    neural, scaler = train_neural(X[train], y[train], args.seed)
    neural_pred = (neural_probability(neural, scaler, X[val]) >= 0.5).astype(int)
    rows.append({"model": "pytorch_mlp", "split": "validation",
                 **metrics(y[val], neural_pred)})

    best_name = max(rows, key=lambda row: (row["f1"], row["recall"], row["accuracy"]))["model"]
    args.models.mkdir(parents=True, exist_ok=True)
    if best_name == "pytorch_mlp":
        best, scaler = train_neural(X[train_val], y[train_val], args.seed)
        probabilities = neural_probability(best, scaler, X[test])
        torch.save({"state_dict": best.state_dict(), "input_size": X.shape[1],
                    "mean": scaler.mean_, "scale": scaler.scale_}, args.models / "best_model.pt")
        artifact = "best_model.pt"
    else:
        best = candidates[best_name].fit(X[train_val], y[train_val])
        probabilities = best.predict_proba(X[test])[:, 1]
        joblib.dump(best, args.models / "best_model.joblib")
        artifact = "best_model.joblib"
    test_metrics = metrics(y[test], (probabilities >= 0.5).astype(int))
    rows.append({"model": best_name, "split": "held_out_test", **test_metrics})

    metadata = {"best_model": best_name, "artifact": artifact, "feature_names": FEATURE_NAMES,
                "decision_threshold": 0.5, "uncertainty_threshold": 0.70,
                "seed": args.seed, "dataset_rows": len(frame),
                "participants": int(frame.participant_id.nunique()),
                "split_participants": {
                    "train": sorted(set(groups[train])), "validation": sorted(set(groups[val])),
                    "test": sorted(set(groups[test])),
                }}
    (args.models / "metadata.json").write_text(json.dumps(metadata, indent=2))
    args.results.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(args.results / "model_comparison.csv", index=False)
    (args.results / "experiment.json").write_text(json.dumps(
        {"metadata": metadata, "metrics": comparison.to_dict(orient="records")}, indent=2))
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Selected {best_name}; held-out participants: {metadata['split_participants']['test']}")


if __name__ == "__main__":
    main()
