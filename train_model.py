"""
train_model.py
--------------
End-to-end SUPERVISED-LEARNING pipeline for MediScan AI (INT395).

For every imaging modality (chest X-ray, brain MRI, head CT, thyroid US):

  1. Data loading & exploration     (Unit I)   - folder scan, class balance
  2. Deep feature extraction        (transfer learning with ResNet50)
  3. Preprocessing pipeline         (Unit I/VI) - StandardScaler -> PCA
  4. Benchmark 8 classifiers with Stratified K-Fold CV (Unit II/III/VI)
        Logistic Regression, kNN, Decision Tree, SVM, Naive Bayes,
        Random Forest, Gradient Boosting, Stacking ensemble
  5. Hyper-parameter tuning         (Unit III) - GridSearchCV + RandomizedSearchCV
  6. Hold-out test evaluation       (Unit II)  - accuracy, precision, recall,
        F1, ROC-AUC, confusion matrix
  7. Learning curve + permutation importance (Unit III/VI)
  8. Serialisation with joblib      (Unit VI)  - one bundle per modality

Usage:
    python train_model.py                          # all modalities
    python train_model.py --datasets chest_xray    # just one
    python train_model.py --backend classic        # no PyTorch needed
    python train_model.py --quick                  # skip slow models/search
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import loguniform
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, learning_curve, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import (CACHE_DIR, DATA_ROOT, DATASETS, IMG_EXT, METRIC_DIR, MODEL_DIR, ROOT)
from features import get_extractor

warnings.filterwarnings("ignore")
SEED = 42


# --------------------------------------------------------------------- data
def ensure_data(spec: dict) -> Path | None:
    """Finds data/<folder>; auto-extracts the Kaggle zip if only the zip exists."""
    target = DATA_ROOT / spec["folder"]
    if target.is_dir() and any(target.iterdir()):
        return _descend(target)
    for d in (DATA_ROOT, ROOT, Path.cwd()):
        z = d / spec["zip"]
        if z.is_file():
            print(f"  extracting {z} ...")
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(target)
            return _descend(target)
    return None


def _descend(p: Path) -> Path:
    """If a zip had one wrapper folder, step into it."""
    kids = [k for k in p.iterdir() if not k.name.startswith(".")]
    if len(kids) == 1 and kids[0].is_dir() and kids[0].name not in ("train", "val", "test"):
        return _descend(kids[0])
    return p


def collect(spec: dict, root: Path) -> pd.DataFrame:
    """Returns DataFrame[path, label, split] with split in {'dev','test'}."""
    rows = []
    if spec["layout"] == "split":
        for split in ("train", "val", "test"):
            sd = root / split
            if not sd.is_dir():
                continue
            for cd in sorted(p for p in sd.iterdir() if p.is_dir()):
                for f in sorted(cd.iterdir()):
                    if f.suffix.lower() in IMG_EXT:
                        rows.append((str(f), cd.name, "test" if split == "test" else "dev"))
    else:  # flat: root/<class>/*.jpg  -> stratified 80/20 split
        for cd in sorted(p for p in root.iterdir() if p.is_dir()):
            for f in sorted(cd.iterdir()):
                if f.suffix.lower() in IMG_EXT:
                    rows.append((str(f), cd.name, "dev"))
    df = pd.DataFrame(rows, columns=["path", "label", "split"])
    if spec["layout"] == "flat" and len(df):
        _, te = train_test_split(df.index, test_size=0.2, stratify=df["label"], random_state=SEED)
        df.loc[te, "split"] = "test"
    return df


def extract_all(extractor, paths, cache_file: Path) -> np.ndarray:
    paths = list(paths)
    if cache_file.is_file():
        c = np.load(cache_file, allow_pickle=True)
        if list(c["paths"]) == paths:
            print("  using cached features")
            return c["X"]
    feats = []
    for i in range(0, len(paths), 16):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + 16]]
        feats.append(extractor.extract_batch(imgs))
        print(f"  features {min(i + 16, len(paths))}/{len(paths)}", end="\r")
    X = np.vstack(feats)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, X=X, paths=np.array(paths))
    print()
    return X


# ------------------------------------------------------------------ models
def candidates():
    lr = lambda: LogisticRegression(max_iter=3000)
    return {
        "Logistic Regression": lr(),
        "k-Nearest Neighbors": KNeighborsClassifier(5, weights="distance"),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "SVM (RBF)": SVC(probability=True, random_state=SEED),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(200, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "Stacking Ensemble": StackingClassifier(
            [("lr", lr()), ("svm", SVC(probability=True, random_state=SEED)),
             ("rf", RandomForestClassifier(150, random_state=SEED))],
            final_estimator=lr(), cv=3),
    }


GRIDS = {
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10]},
    "k-Nearest Neighbors": {"clf__n_neighbors": [3, 5, 7, 9]},
    "Decision Tree": {"clf__max_depth": [3, 5, 8, None]},
    "SVM (RBF)": {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001]},
    "Naive Bayes": {"clf__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
    "Random Forest": {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 8]},
    "Gradient Boosting": {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1]},
}
RANDOM_SPACES = {
    "Logistic Regression": {"clf__C": loguniform(1e-3, 1e2)},
    "SVM (RBF)": {"clf__C": loguniform(1e-1, 1e3), "clf__gamma": loguniform(1e-4, 1e-1)},
}


def make_pipe(est, n_comp):
    return Pipeline([("scale", StandardScaler()), ("pca", PCA(n_comp, random_state=SEED)), ("clf", est)])


def _f(x):
    return float(np.round(x, 4))


# -------------------------------------------------------------------- main
def train_one(key: str, backend: str, quick: bool, folds: int):
    spec = DATASETS[key]
    print(f"\n{'=' * 70}\n{spec['icon']}  {spec['title']}  ({key})\n{'=' * 70}")
    root = ensure_data(spec)
    if root is None:
        print(f"  !! data not found. Put the extracted folder in data/{spec['folder']}/ "
              f"or the zip ({spec['zip']}) in data/ - skipping.")
        return
    df = collect(spec, root)
    if df.empty:
        print("  !! no images found - skipping")
        return
    classes = sorted(df["label"].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    y_all = df["label"].map(cidx).to_numpy()
    print(f"  {len(df)} images | classes: {classes}")
    print("  class balance:", df.groupby(["split", "label"]).size().unstack(0).fillna(0).astype(int).to_dict())

    extractor = get_extractor(backend)
    print(f"  feature backend: {extractor.name}")
    X_all = extract_all(extractor, df["path"], CACHE_DIR / f"{key}_{extractor.name}.npz")

    dev = (df["split"] == "dev").to_numpy()
    X_dev, y_dev, X_te, y_te = X_all[dev], y_all[dev], X_all[~dev], y_all[~dev]
    n_comp = int(max(2, min(40, int(len(y_dev) * 0.75) - 1)))
    n_splits = int(max(2, min(folds, np.bincount(y_dev).min())))
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    print(f"  dev={len(y_dev)} test={len(y_te)} | PCA={n_comp} comps | {n_splits}-fold stratified CV")

    # ---- benchmark classifiers -------------------------------------------
    models = candidates()
    if quick:
        for k in ("Gradient Boosting", "Stacking Ensemble"):
            models.pop(k)
    scoring = {"acc": "accuracy", "f1": "f1_macro", "prec": "precision_macro", "rec": "recall_macro"}
    cv_rows = []
    for name, est in models.items():
        t0 = time.time()
        r = cross_validate(make_pipe(est, n_comp), X_dev, y_dev, cv=cv, scoring=scoring, error_score=np.nan)
        if np.isnan(r["test_f1"]).all():
            continue
        row = dict(model=name, time_s=_f(time.time() - t0))
        for m in scoring:
            row[f"{m}_mean"] = _f(np.nanmean(r[f"test_{m}"]))
            row[f"{m}_std"] = _f(np.nanstd(r[f"test_{m}"]))
        cv_rows.append(row)
        print(f"  {name:<22} CV acc={row['acc_mean']:.3f}  F1={row['f1_mean']:.3f}  ({row['time_s']}s)")
    cv_rows.sort(key=lambda r: -r["f1_mean"])
    best_name = cv_rows[0]["model"]
    print(f"  -> best family by CV macro-F1: {best_name}")

    # ---- hyper-parameter tuning (grid vs random) -------------------------
    tuning = {"model": best_name, "baseline_f1": cv_rows[0]["f1_mean"], "grid": None, "random": None, "winner": "default"}
    best_pipe = make_pipe(models[best_name], n_comp)
    if best_name in GRIDS:
        g = GridSearchCV(make_pipe(models[best_name], n_comp), GRIDS[best_name], cv=cv, scoring="f1_macro")
        g.fit(X_dev, y_dev)
        tuning["grid"] = dict(best_score=_f(g.best_score_), best_params={k: str(v) for k, v in g.best_params_.items()})
        cand = [("grid", g.best_score_, g.best_estimator_)]
        if not quick:
            space = RANDOM_SPACES.get(best_name, GRIDS[best_name])
            size = int(np.prod([len(v) for v in space.values()])) if best_name not in RANDOM_SPACES else 12
            rs = RandomizedSearchCV(make_pipe(models[best_name], n_comp), space, n_iter=min(12, size),
                                    cv=cv, scoring="f1_macro", random_state=SEED)
            rs.fit(X_dev, y_dev)
            tuning["random"] = dict(best_score=_f(rs.best_score_), best_params={k: str(v) for k, v in rs.best_params_.items()})
            cand.append(("random", rs.best_score_, rs.best_estimator_))
        win = max(cand, key=lambda c: c[1])
        if win[1] >= cv_rows[0]["f1_mean"]:
            tuning["winner"], best_pipe = win[0], win[2]
        print(f"  tuning: grid={tuning['grid']['best_score']} random={(tuning['random'] or {}).get('best_score')} "
              f"baseline={cv_rows[0]['f1_mean']} -> {tuning['winner']}")

    # ---- final fit + hold-out evaluation --------------------------------
    best_pipe.fit(X_dev, y_dev)
    pred = best_pipe.predict(X_te)
    proba = best_pipe.predict_proba(X_te)
    nC = len(classes)
    try:
        auc = roc_auc_score(y_te, proba[:, 1]) if nC == 2 else roc_auc_score(
            y_te, proba, multi_class="ovr", average="macro", labels=list(range(nC)))
    except ValueError:
        auc = float("nan")
    test = dict(
        accuracy=_f(accuracy_score(y_te, pred)),
        precision=_f(precision_score(y_te, pred, average="macro", zero_division=0)),
        recall=_f(recall_score(y_te, pred, average="macro", zero_division=0)),
        f1=_f(f1_score(y_te, pred, average="macro", zero_division=0)),
        roc_auc=_f(auc), n_test=int(len(y_te)),
        confusion_matrix=confusion_matrix(y_te, pred, labels=list(range(nC))).tolist(),
        report=classification_report(y_te, pred, labels=list(range(nC)), target_names=classes,
                                     output_dict=True, zero_division=0),
    )
    if nC == 2:
        fpr, tpr, _ = roc_curve(y_te, proba[:, 1])
        test["roc"] = dict(fpr=[_f(v) for v in fpr], tpr=[_f(v) for v in tpr])
    print(f"  TEST  acc={test['accuracy']}  P={test['precision']}  R={test['recall']}  "
          f"F1={test['f1']}  AUC={test['roc_auc']}")

    # ---- learning curve & permutation importance -------------------------
    lc = None
    try:
        sizes, tr, va = learning_curve(best_pipe, X_dev, y_dev, cv=cv, scoring="accuracy",
                                       train_sizes=np.linspace(0.3, 1.0, 5), error_score=np.nan)
        lc = dict(sizes=sizes.tolist(), train=np.nanmean(tr, 1).round(4).tolist(), val=np.nanmean(va, 1).round(4).tolist())
    except Exception as e:  # noqa
        print("  learning curve skipped:", e)
    Z_te = best_pipe[:-1].transform(X_te)
    pi = permutation_importance(best_pipe.named_steps["clf"], Z_te, y_te, n_repeats=10, random_state=SEED)
    order = np.argsort(-pi.importances_mean)[:10]
    importance = [dict(component=f"PC{int(i) + 1}", importance=_f(pi.importances_mean[i])) for i in order]

    # ---- reference library for image matching + 3-D map ------------------
    Xn = X_all / (np.linalg.norm(X_all, axis=1, keepdims=True) + 1e-12)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -1)
    ood_threshold = float(np.percentile(S.max(1), 2))
    viz = Pipeline([("scale", StandardScaler()), ("pca", PCA(3, random_state=SEED))]).fit(X_all)

    bundle = dict(
        pipeline=best_pipe, classes=classes, backend=extractor.name, model_name=best_name,
        lib_feats=X_all.astype(np.float32), lib_labels=y_all,
        lib_paths=[str(Path(p).relative_to(DATA_ROOT)) if DATA_ROOT in Path(p).parents else p for p in df["path"]],
        lib_split=df["split"].to_numpy(), viz=viz, lib_coords=viz.transform(X_all),
        ood_threshold=ood_threshold, key=key,
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_DIR / f"{key}.joblib", compress=3)
    metrics = dict(key=key, title=spec["title"], backend=extractor.name, model=best_name, classes=classes,
                   n_images=int(len(df)), n_dev=int(len(y_dev)), n_test=int(len(y_te)), pca_components=n_comp,
                   cv_folds=n_splits, cv=cv_rows, tuning=tuning, test=test, learning_curve=lc,
                   importance=importance, class_counts={c: int((df["label"] == c).sum()) for c in classes})
    (METRIC_DIR / f"{key}.json").write_text(json.dumps(metrics, indent=2))
    print(f"  saved artifacts/models/{key}.joblib")


def main():
    ap = argparse.ArgumentParser(description="Train MediScan AI supervised models.")
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--backend", default="auto", choices=["auto", "resnet50", "classic"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="skip slow models and random search")
    a = ap.parse_args()
    for k in a.datasets:
        train_one(k, a.backend, a.quick, a.folds)
    print("\nDone. Launch the UI with:  streamlit run app.py")


if __name__ == "__main__":
    main()
