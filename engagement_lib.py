"""Shared code for the improvement experiments on the WACV frame-level engagement features.

Used by:
  01_models_protocol_imbalance.ipynb
  02_efficiency.ipynb
  03_reliability.ipynb

Everything here runs on the extracted feature CSV only (no images / videos).
"""
import os
import gzip
import io
import time
import tempfile
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             balanced_accuracy_score)

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "Frame-level-student-engagement", "WACV_train_data.csv")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
os.makedirs(FIGS, exist_ok=True)

SEEDS = [0, 1, 2]          # repeated 5-fold CV -> 15 paired scores per model
N_SPLITS = 5
N_CLASSES = 3
NOISE_LEVELS = [0.0, 0.01, 0.05, 0.1, 0.15, 0.2]


# ----------------------------------------------------------------------------- data
def load_data(feature_set="openface"):
    """feature_set='openface' -> the 709 OpenFace features the paper's code uses
    (columns from gaze_0_x onward); 'all' -> all 1645 columns (adds 468 MediaPipe points)."""
    df = pd.read_csv(DATA)
    y = df["Label_y"].values.astype(int)
    if feature_set == "openface":
        X = df.loc[:, "gaze_0_x":].drop(columns=["Label_y"])
    else:
        X = df.drop(columns=["Label_y"])
    return X.values.astype(np.float32), y, list(X.columns)


def cv_splits(y, seed):
    return list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


# ----------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred):
    r = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_c0": r[0], "recall_c1": r[1], "recall_c2": r[2],
    }


def ece_score(probs, y, n_bins=15):
    conf = probs.max(1); pred = probs.argmax(1); correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def nll_score(probs, y):
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1))))


def brier_score(probs, y):
    oh = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - oh) ** 2, 1)))


def risk_coverage(probs, y):
    """Selective prediction: sort by confidence, return coverage and error (risk) arrays and AURC."""
    conf = probs.max(1); correct = probs.argmax(1) == y
    order = np.argsort(-conf)
    c = correct[order]
    n = np.arange(1, len(y) + 1)
    coverage = n / len(y)
    risk = 1 - np.cumsum(c) / n
    return coverage, risk, float(np.mean(risk))


# ----------------------------------------------------------------------------- training helpers
def class_weights(y):
    counts = np.bincount(y, minlength=N_CLASSES)
    return {c: len(y) / (N_CLASSES * counts[c]) for c in range(N_CLASSES)}


def noise_augment(X, y, levels=(0.01, 0.05, 0.1), copies=1, seed=0):
    """Add `copies` noisy copies of the training set; each row gets a noise std drawn from `levels`.
    Noise is added in the raw feature space, the same space the noise test uses."""
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for _ in range(copies):
        std = rng.choice(levels, size=(len(X), 1))
        Xs.append(X + rng.normal(0, 1, X.shape).astype(np.float32) * std.astype(np.float32))
        ys.append(y)
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys)


def smote(X, y, seed=0):
    from imblearn.over_sampling import SMOTE
    return SMOTE(random_state=seed).fit_resample(X, y)


# ----------------------------------------------------------------------------- models
class XGBModel:
    """XGBoost with optional class weighting, SMOTE, noise augmentation and top-k feature selection."""

    def __init__(self, weighted=False, use_smote=False, noise_aug=False, topk=None, **params):
        self.weighted, self.use_smote, self.noise_aug, self.topk = weighted, use_smote, noise_aug, topk
        self.params = dict(eval_metric="mlogloss", n_jobs=-1, tree_method="hist")
        self.params.update(params)

    def fit(self, X, y, seed=0):
        from xgboost import XGBClassifier
        self.cols = np.arange(X.shape[1])
        if self.topk:  # feature selection inside the training fold only
            sel = XGBClassifier(**self.params, random_state=seed).fit(X, y)
            self.cols = np.argsort(-sel.feature_importances_)[: self.topk]
        X = X[:, self.cols]
        if self.use_smote:
            X, y = smote(X, y, seed)
        if self.noise_aug:
            X, y = noise_augment(X, y, seed=seed)
        sw = None
        if self.weighted:
            cw = class_weights(y); sw = np.array([cw[c] for c in y])
        self.model = XGBClassifier(**self.params, random_state=seed)
        self.model.fit(X, y, sample_weight=sw)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X[:, self.cols])


def build_keras(arch, n_features, n_classes=N_CLASSES):
    import keras
    from keras import layers
    inp = keras.Input((n_features, 1))
    if arch == "paper_cnn":            # exactly the paper's Tab_CNN.py
        x = layers.Conv1D(64, 3, activation="relu")(inp)
        x = layers.Conv1D(64, 3, activation="relu")(x)
        x = layers.Dropout(0.5)(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Flatten()(x)
        x = layers.Dense(100, activation="relu")(x)
    elif arch == "gap_cnn":            # same conv stack, Flatten -> GlobalAveragePooling1D
        x = layers.Conv1D(64, 3, activation="relu")(inp)
        x = layers.Conv1D(64, 3, activation="relu")(x)
        x = layers.Dropout(0.5)(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(100, activation="relu")(x)
    elif arch == "compact_cnn":        # few filters + strided conv + heavy pooling, small flatten
        x = layers.Conv1D(16, 3, strides=2, activation="relu")(inp)
        x = layers.Conv1D(16, 3, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        x = layers.MaxPooling1D(4)(x)
        x = layers.Flatten()(x)
        x = layers.Dense(32, activation="relu")(x)
    elif arch == "mlp":                # small MLP on the flat feature vector
        x = layers.Flatten()(inp)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
    else:
        raise ValueError(arch)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name=arch)


class KerasModel:
    """Keras model with standardisation, optional early stopping, class weights, focal loss,
    SMOTE and noise augmentation. epochs=1 & early_stop=False reproduces the released paper code."""

    def __init__(self, arch, epochs=100, early_stop=True, weighted=False, focal=False,
                 use_smote=False, noise_aug=False, batch_size=32, lr=1e-3):
        self.arch, self.epochs, self.early_stop = arch, epochs, early_stop
        self.weighted, self.focal, self.use_smote, self.noise_aug = weighted, focal, use_smote, noise_aug
        self.batch_size, self.lr = batch_size, lr

    def fit(self, X, y, seed=0):
        import keras
        keras.utils.set_random_seed(seed)
        if self.early_stop:   # inner validation split taken from the training fold only
            X, Xv, y, yv = train_test_split(X, y, test_size=0.1, stratify=y, random_state=seed)
        if self.use_smote:
            X, y = smote(X, y, seed)
        if self.noise_aug:
            X, y = noise_augment(X, y, seed=seed)
        self.scaler = StandardScaler().fit(X)
        Xs = self._prep(X)
        self.model = build_keras(self.arch, X.shape[1])
        if self.focal:
            loss = keras.losses.CategoricalFocalCrossentropy(gamma=2.0)
        else:
            loss = "categorical_crossentropy"
        self.model.compile(optimizer=keras.optimizers.Adam(self.lr), loss=loss, metrics=["accuracy"])
        kw = dict(epochs=self.epochs, batch_size=self.batch_size, verbose=0)
        if self.weighted:
            kw["class_weight"] = class_weights(y)
        if self.early_stop:
            self.val_data = (Xv, yv)
            kw["validation_data"] = (self._prep(Xv), keras.utils.to_categorical(yv, N_CLASSES))
            kw["callbacks"] = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                                             restore_best_weights=True)]
        self.history = self.model.fit(Xs, keras.utils.to_categorical(y, N_CLASSES), **kw)
        self.epochs_run = len(self.history.history["loss"])
        return self

    def _prep(self, X):
        Xs = self.scaler.transform(X).astype(np.float32)
        return np.nan_to_num(Xs)[..., None]

    def predict_proba(self, X):
        return self.model.predict(self._prep(X), verbose=0, batch_size=1024)

    def logits(self, X):
        """Log-probabilities (used for temperature scaling)."""
        return np.log(np.clip(self.predict_proba(X), 1e-12, 1))


# ----------------------------------------------------------------------------- cross-validation
def run_cv(name, make_model, X, y, seeds=SEEDS, verbose=True):
    """Repeated stratified 5-fold CV. Returns (per-fold metrics DataFrame, out-of-fold probs per seed)."""
    rows, oof = [], {}
    for seed in seeds:
        P = np.zeros((len(y), N_CLASSES), np.float32)
        for k, (tr, te) in enumerate(cv_splits(y, seed)):
            t0 = time.perf_counter()
            m = make_model().fit(X[tr], y[tr], seed=seed)
            fit_s = time.perf_counter() - t0
            P[te] = m.predict_proba(X[te])
            r = metrics(y[te], P[te].argmax(1))
            r.update(model=name, seed=seed, fold=k, fit_seconds=fit_s,
                     epochs_run=getattr(m, "epochs_run", np.nan))
            rows.append(r)
        oof[seed] = P
        if verbose:
            d = pd.DataFrame([r for r in rows if r["seed"] == seed])
            print(f"  {name:<34} seed {seed}: acc {d.accuracy.mean():.4f}  macroF1 {d.macro_f1.mean():.4f}"
                  f"  recall_c0 {d.recall_c0.mean():.3f}")
    return pd.DataFrame(rows), oof


def summarize(df, cols=("accuracy", "balanced_acc", "macro_f1", "weighted_f1", "recall_c0")):
    g = df.groupby("model", sort=False)
    out = pd.DataFrame({c: g[c].mean().map(lambda v: f"{v*100:.2f}") + " ± " +
                           g[c].std().map(lambda v: f"{v*100:.2f}") for c in cols})
    out["fit_s/fold"] = g["fit_seconds"].mean().round(2)
    return out


def wilcoxon_vs(df, baseline, metric="macro_f1"):
    """Paired Wilcoxon signed-rank test of every model vs `baseline` over the 15 (seed, fold) pairs."""
    from scipy.stats import wilcoxon
    base = df[df.model == baseline].sort_values(["seed", "fold"])[metric].values
    rows = []
    for name in df.model.unique():
        if name == baseline:
            continue
        v = df[df.model == name].sort_values(["seed", "fold"])[metric].values
        diff = v - base
        p = wilcoxon(v, base).pvalue if np.any(diff != 0) else 1.0
        rows.append({"model": name, f"mean_diff_{metric}(pts)": round(diff.mean() * 100, 2),
                     "wins/15": int((diff > 0).sum()), "p_value": p, "significant(p<0.05)": p < 0.05})
    return pd.DataFrame(rows)


def mcnemar_vs(y, p_a, p_b):
    """McNemar test on out-of-fold predictions of two models (same seed)."""
    from scipy.stats import chi2
    a = p_a.argmax(1) == y; b = p_b.argmax(1) == y
    n01 = int(np.sum(a & ~b)); n10 = int(np.sum(~a & b))
    stat = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
    return n01, n10, float(1 - chi2.cdf(stat, 1))


# ----------------------------------------------------------------------------- efficiency helpers
def keras_size_bytes(model):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.keras"); model.save(p)
        raw = open(p, "rb").read()
    return len(raw), len(gzip.compress(raw))


def weights_gzip_bytes(model):
    buf = io.BytesIO()
    np.savez(buf, *model.get_weights())
    raw = buf.getvalue()
    return len(raw), len(gzip.compress(raw))


def latency_ms(fn, x_one, x_batch, reps=200):
    """Median single-frame latency (ms) and batch throughput (frames/s)."""
    for _ in range(10):
        fn(x_one)
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(x_one); t.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); fn(x_batch); tb = time.perf_counter() - t0
    return float(np.median(t) * 1000), float(len(x_batch) / tb)
