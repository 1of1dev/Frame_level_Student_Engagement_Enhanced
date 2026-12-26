"""Generates the three experiment notebooks. Run: .venv/Scripts/python tools/make_notebooks.py"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def save(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("MD:") else nbf.v4.new_code_cell(c.strip("\n"))
                for c in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, os.path.join(HERE, name))
    print("wrote", name)


SETUP = r'''
import os, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import engagement_lib as L
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
X, y, cols = L.load_data("openface")          # the 709 OpenFace features used by the paper's code
print("X:", X.shape, " class counts:", np.bincount(y))
'''

# =====================================================================================
nb1 = [
"MD:# 01 · Models, evaluation protocol and class imbalance\n\n"
"All results use **repeated stratified 5-fold CV (5 folds × 3 seeds = 15 paired scores per model)**, the same "
"splits for every model, and report macro metrics next to accuracy. Feature set: the **709 OpenFace features** "
"used by the paper's released code, unless stated otherwise.\n\n"
"Sections: A) paper models reproduced + lightweight models, B) class-imbalance handling, "
"C) feature selection, D) significance tests.",
SETUP,
"MD:## A · Paper models and lightweight alternatives\n\n"
"* `XGB (1645 feats, A2 baseline)` – our Assignment 2 baseline (all columns incl. MediaPipe points)\n"
"* `XGB (paper)` – default XGBoost on the 709 features\n"
"* `Paper CNN (1 epoch, as released)` – the released `Tab_CNN` code trains for exactly one epoch\n"
"* `Paper CNN (trained)` – same network trained properly (early stopping on an inner validation split)\n"
"* `GAP-CNN` – same conv stack, `Flatten` → `GlobalAveragePooling1D` (removes the 2.25M-param dense layer)\n"
"* `Compact CNN` – 16 filters, strided conv + pooling\n"
"* `MLP` – 128-64 hidden units",
r'''
X_all, _, _ = L.load_data("all")
results, oof = [], {}
def run(name, make, Xm=X):
    df, P = L.run_cv(name, make, Xm, y)
    results.append(df); oof[name] = P

run("XGB (1645 feats, A2 baseline)", lambda: L.XGBModel(), X_all)
run("XGB (paper)",                   lambda: L.XGBModel())
run("Paper CNN (1 epoch, as released)", lambda: L.KerasModel("paper_cnn", epochs=1, early_stop=False))
run("Paper CNN (trained)",           lambda: L.KerasModel("paper_cnn"))
run("GAP-CNN",                       lambda: L.KerasModel("gap_cnn"))
run("Compact CNN",                   lambda: L.KerasModel("compact_cnn"))
run("MLP",                           lambda: L.KerasModel("mlp"))
''',
r'''
A = pd.concat(results, ignore_index=True)
A.to_csv(f"{L.RESULTS}/01A_cv_folds.csv", index=False)
tabA = L.summarize(A); tabA.to_csv(f"{L.RESULTS}/01A_summary.csv"); tabA
''',
r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
order = list(A.model.unique())
sns.boxplot(data=A, y="model", x="accuracy", order=order, ax=ax[0], color="#8fb3d9")
sns.boxplot(data=A, y="model", x="macro_f1", order=order, ax=ax[1], color="#e3a37a")
ax[1].set_yticklabels([]); ax[1].set_ylabel("")
ax[0].set_title("Accuracy (15 folds)"); ax[1].set_title("Macro-F1 (15 folds)")
plt.tight_layout(); plt.savefig(f"{L.FIGS}/01A_models_boxplot.png", dpi=200); plt.show()
''',
"MD:## B · Class imbalance (class 0 = 6% of frames)\n\n"
"Applied **inside each training fold only** (no leakage into the test fold). Tested on XGBoost and on the MLP.",
r'''
results = []
run("XGB (paper)",           lambda: L.XGBModel())          # re-run so B is self-contained
run("XGB + class weights",   lambda: L.XGBModel(weighted=True))
run("XGB + SMOTE",           lambda: L.XGBModel(use_smote=True))
run("MLP",                   lambda: L.KerasModel("mlp"))
run("MLP + class weights",   lambda: L.KerasModel("mlp", weighted=True))
run("MLP + focal loss",      lambda: L.KerasModel("mlp", focal=True))
run("MLP + SMOTE",           lambda: L.KerasModel("mlp", use_smote=True))
B = pd.concat(results, ignore_index=True)
B.to_csv(f"{L.RESULTS}/01B_cv_folds.csv", index=False)
tabB = L.summarize(B, cols=("accuracy", "balanced_acc", "macro_f1", "recall_c0", "recall_c1", "recall_c2"))
tabB.to_csv(f"{L.RESULTS}/01B_summary.csv"); tabB
''',
r'''
rec = B.groupby("model", sort=False)[["recall_c0", "recall_c1", "recall_c2"]].mean() * 100
ax = rec.plot.bar(figsize=(10, 4.5), rot=20, color=["#c0504d", "#4f81bd", "#9bbb59"])
ax.set_ylabel("Recall (%)"); ax.set_title("Per-class recall with imbalance handling (mean of 15 folds)")
ax.legend(["class 0 (low)", "class 1 (medium)", "class 2 (high)"])
plt.tight_layout(); plt.savefig(f"{L.FIGS}/01B_per_class_recall.png", dpi=200); plt.show()
''',
"MD:## C · Feature selection (top-k XGBoost importances, chosen inside each training fold)",
r'''
results = []
run("XGB (paper)", lambda: L.XGBModel())
for k in [50, 100, 200]:
    run(f"XGB top-{k} features", lambda k=k: L.XGBModel(topk=k))
C = pd.concat(results, ignore_index=True)
C.to_csv(f"{L.RESULTS}/01C_cv_folds.csv", index=False)
tabC = L.summarize(C); tabC.to_csv(f"{L.RESULTS}/01C_summary.csv"); tabC
''',
"MD:## D · Significance tests\n\nPaired Wilcoxon signed-rank test on the 15 (seed, fold) macro-F1 / accuracy scores, "
"and McNemar's test on the seed-0 out-of-fold predictions.",
r'''
allres = pd.concat([A, B[~B.model.isin(A.model)], C[~C.model.isin(A.model)]], ignore_index=True)
allres.to_csv(f"{L.RESULTS}/01_all_cv_folds.csv", index=False)
for base in ["XGB (paper)", "Paper CNN (trained)"]:
    for met in ["macro_f1", "accuracy"]:
        t = L.wilcoxon_vs(allres, base, met)
        t.to_csv(f"{L.RESULTS}/01D_wilcoxon_vs_{base.split()[0]}_{met}.csv", index=False)
        print(f"\n=== vs {base} — {met} ==="); print(t.to_string(index=False))
''',
r'''
rows = []
for name in oof:
    if name in ("XGB (paper)",): continue
    n01, n10, p = L.mcnemar_vs(y, oof["XGB (paper)"][0], oof[name][0])
    rows.append({"model": name, "XGB right / model wrong": n01, "XGB wrong / model right": n10, "McNemar p": p})
mc = pd.DataFrame(rows); mc.to_csv(f"{L.RESULTS}/01D_mcnemar_vs_XGB.csv", index=False); mc
''',
]

# =====================================================================================
nb2 = [
"MD:# 02 · Efficiency: model size, latency, quantization and pruning\n\n"
"One fixed 80/20 stratified split (seed 42, same as the Assignment 2 baseline). For every model: parameters, "
"file size, gzip size, single-frame latency and batch throughput on this CPU. Then post-training int8 "
"quantization (TFLite) and magnitude pruning.",
SETUP,
r'''
import time, tensorflow as tf, keras
from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
models = {
    "XGB (paper)":         L.XGBModel(),
    "Paper CNN (trained)": L.KerasModel("paper_cnn"),
    "GAP-CNN":             L.KerasModel("gap_cnn"),
    "Compact CNN":         L.KerasModel("compact_cnn"),
    "MLP":                 L.KerasModel("mlp"),
}
for n, m in models.items():
    m.fit(Xtr, ytr, seed=0); print("trained", n)
''',
r'''
rows = []
for n, m in models.items():
    P = m.predict_proba(Xte); r = L.metrics(yte, P.argmax(1))
    if n.startswith("XGB"):
        import tempfile, gzip
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.ubj"); m.model.save_model(p); raw = open(p, "rb").read()
        size, gz = len(raw), len(gzip.compress(raw))
        params = sum(int(t.count("[f")) for t in m.model.get_booster().get_dump())   # split nodes
        fn = lambda a: m.model.predict_proba(a)
        x1, xb = Xte[:1], Xte
    else:
        size, gz = L.keras_size_bytes(m.model); params = m.model.count_params()
        fn = lambda a, mm=m.model: mm(a, training=False)
        x1, xb = m._prep(Xte[:1]), m._prep(Xte)
    lat, thr = L.latency_ms(fn, x1, xb)
    rows.append({"model": n, "params (XGB: split nodes)": params, "size_KB": size / 1024, "gzip_KB": gz / 1024,
                 "latency_ms/frame": lat, "throughput_frames/s": thr,
                 "accuracy": r["accuracy"] * 100, "macro_f1": r["macro_f1"] * 100})
eff = pd.DataFrame(rows).round(2); eff.to_csv(f"{L.RESULTS}/02A_efficiency.csv", index=False); eff
''',
r'''
fig, ax = plt.subplots(figsize=(7.5, 4.8))
k = eff[~eff.model.str.startswith("XGB")]
ax.scatter(k["params (XGB: split nodes)"], k["macro_f1"], s=90)
for _, r in k.iterrows():
    ax.annotate(r.model, (r["params (XGB: split nodes)"], r.macro_f1), xytext=(6, 4), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("Trainable parameters (log scale)"); ax.set_ylabel("Macro-F1 (%)")
ax.set_title("Accuracy vs model size (neural models)")
plt.tight_layout(); plt.savefig(f"{L.FIGS}/02A_size_vs_f1.png", dpi=200); plt.show()
''',
"MD:## B · Post-training quantization (TFLite)\n\n`float32` = plain TFLite conversion, `dynamic int8` = int8 weights, "
"`full int8` = int8 weights and activations (representative dataset from the training split).",
r'''
import tempfile
def to_tflite(kmodel, mode, rep_X):
    d = tempfile.mkdtemp(); kmodel.export(d, format="tf_saved_model", verbose=False)
    conv = tf.lite.TFLiteConverter.from_saved_model(d)
    if mode != "float32":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if mode == "full int8":
        def rep():
            for i in range(0, 300):
                yield [rep_X[i:i + 1].astype(np.float32)]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    return conv.convert()

def tflite_predict(blob, Xp):
    it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    def one(x):
        it.set_tensor(i["index"], x.astype(np.float32)); it.invoke(); return it.get_tensor(o["index"])
    out = np.vstack([one(Xp[j:j + 1]) for j in range(len(Xp))])
    return out, one

rows = []
for n in ["Paper CNN (trained)", "GAP-CNN", "Compact CNN", "MLP"]:
    m = models[n]; Xp = m._prep(Xte); Xr = m._prep(Xtr)
    for mode in ["float32", "dynamic int8", "full int8"]:
        try:
            blob = to_tflite(m.model, mode, Xr)
            P, one = tflite_predict(blob, Xp); r = L.metrics(yte, P.argmax(1))
            lat, _ = L.latency_ms(one, Xp[:1], Xp[:1], reps=300)
            rows.append({"model": n, "format": mode, "size_KB": len(blob) / 1024, "latency_ms/frame": lat,
                         "accuracy": r["accuracy"] * 100, "macro_f1": r["macro_f1"] * 100})
        except Exception as e:
            rows.append({"model": n, "format": mode, "error": str(e)[:120]})
        print(n, mode, "done")
q = pd.DataFrame(rows).round(2); q.to_csv(f"{L.RESULTS}/02B_quantization.csv", index=False); q
''',
"MD:## C · Magnitude pruning\n\nThe smallest-magnitude weights of every Dense/Conv kernel are set to zero, then the "
"network is fine-tuned for 5 epochs with the zeros kept fixed. Sparse weights compress well, so size is "
"reported as gzip of the weights.",
r'''
class KeepMask(keras.callbacks.Callback):
    def __init__(self, masks): super().__init__(); self.masks = masks
    def on_train_batch_end(self, batch, logs=None):
        for layer, mk in self.masks: w = layer.get_weights(); w[0] = w[0] * mk; layer.set_weights(w)

def prune_eval(wrapper, sparsity, finetune_epochs=5):
    base = wrapper.model
    mdl = keras.models.clone_model(base); mdl.set_weights(base.get_weights())
    masks = []
    for layer in mdl.layers:
        w = layer.get_weights()
        if w and w[0].ndim >= 2 and sparsity > 0:
            thr = np.quantile(np.abs(w[0]), sparsity); mk = (np.abs(w[0]) > thr).astype(np.float32)
            w[0] = w[0] * mk; layer.set_weights(w); masks.append((layer, mk))
    if sparsity > 0 and finetune_epochs:
        mdl.compile(optimizer=keras.optimizers.Adam(1e-4), loss="categorical_crossentropy")
        mdl.fit(wrapper._prep(Xtr), keras.utils.to_categorical(ytr, 3), epochs=finetune_epochs,
                batch_size=32, verbose=0, callbacks=[KeepMask(masks)])
    P = mdl.predict(wrapper._prep(Xte), verbose=0); r = L.metrics(yte, P.argmax(1))
    raw, gz = L.weights_gzip_bytes(mdl)
    return r, gz

rows = []
for n in ["Paper CNN (trained)", "MLP", "Compact CNN"]:
    for s in [0.0, 0.5, 0.7, 0.8, 0.9, 0.95]:
        r, gz = prune_eval(models[n], s)
        rows.append({"model": n, "sparsity": s, "gzip_weights_KB": gz / 1024,
                     "accuracy": r["accuracy"] * 100, "macro_f1": r["macro_f1"] * 100})
    print(n, "done")
pr = pd.DataFrame(rows).round(2); pr.to_csv(f"{L.RESULTS}/02C_pruning.csv", index=False); pr
''',
r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for n, g in pr.groupby("model", sort=False):
    ax[0].plot(g.sparsity * 100, g.macro_f1, "o-", label=n)
    ax[1].plot(g.sparsity * 100, g.gzip_weights_KB, "o-", label=n)
ax[0].set_xlabel("Sparsity (%)"); ax[0].set_ylabel("Macro-F1 (%)"); ax[0].set_title("Pruning: accuracy")
ax[1].set_xlabel("Sparsity (%)"); ax[1].set_ylabel("gzip size of weights (KB)"); ax[1].set_yscale("log")
ax[1].set_title("Pruning: compressed size"); ax[0].legend()
plt.tight_layout(); plt.savefig(f"{L.FIGS}/02C_pruning.png", dpi=200); plt.show()
''',
]

# =====================================================================================
nb3 = [
"MD:# 03 · Reliability: noise-aware training, calibration and selective prediction\n\n"
"Builds on Assignment 2 (FW1A confidence threshold, FW2B noise test). Models: XGBoost and the MLP, each trained "
"normally and with **noise augmentation** (one extra noisy copy of the training fold, noise std drawn from "
"{0.01, 0.05, 0.1}). 5-fold CV, seeds 0-2. Noise is added in raw feature space, exactly like the FW2B test.",
SETUP,
r'''
from scipy.optimize import minimize_scalar
from sklearn.model_selection import train_test_split

def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def apply_T(P, T): return softmax(np.log(np.clip(P, 1e-12, 1)) / T)
def fit_T(P, yv): return minimize_scalar(lambda T: L.nll_score(apply_T(P, T), yv), bounds=(0.05, 10), method="bounded").x

configs = {
    "XGB":             lambda: L.XGBModel(),
    "XGB + noise aug": lambda: L.XGBModel(noise_aug=True),
    "MLP":             lambda: L.KerasModel("mlp"),
    "MLP + noise aug": lambda: L.KerasModel("mlp", noise_aug=True),
}
noise_rows, calib_rows, store = [], [], {n: {"P": [], "Pcal": [], "y": []} for n in configs}
for seed in L.SEEDS:
    for k, (tr, te) in enumerate(L.cv_splits(y, seed)):
        # hold out 10% of the training fold for temperature scaling (never the test fold)
        tr_fit, tr_cal = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=seed)
        for name, make in configs.items():
            m = make().fit(X[tr_fit], y[tr_fit], seed=seed)
            T = fit_T(m.predict_proba(X[tr_cal]), y[tr_cal])
            rng = np.random.default_rng(1000 + seed * 10 + k)
            for s in L.NOISE_LEVELS:
                Xn = X[te] + (rng.normal(0, s, X[te].shape).astype(np.float32) if s > 0 else 0)
                r = L.metrics(y[te], m.predict_proba(Xn).argmax(1))
                noise_rows.append({"model": name, "seed": seed, "fold": k, "noise": s, **r})
            P = m.predict_proba(X[te]); Pc = apply_T(P, T)
            store[name]["P"].append(P); store[name]["Pcal"].append(Pc); store[name]["y"].append(y[te])
            for tag, PP in [("uncalibrated", P), ("temperature-scaled", Pc)]:
                calib_rows.append({"model": name, "calibration": tag, "seed": seed, "fold": k, "T": T,
                                   "ECE": L.ece_score(PP, y[te]), "NLL": L.nll_score(PP, y[te]),
                                   "Brier": L.brier_score(PP, y[te]),
                                   "AURC": L.risk_coverage(PP, y[te])[2],
                                   "accuracy": L.metrics(y[te], PP.argmax(1))["accuracy"]})
        print(f"seed {seed} fold {k} done")
noise_df = pd.DataFrame(noise_rows); calib_df = pd.DataFrame(calib_rows)
noise_df.to_csv(f"{L.RESULTS}/03A_noise_folds.csv", index=False); calib_df.to_csv(f"{L.RESULTS}/03B_calibration_folds.csv", index=False)
''',
"MD:## A · Noise robustness: normal vs noise-aware training",
r'''
nt = noise_df.pivot_table(index="model", columns="noise", values="accuracy", aggfunc="mean") * 100
nt_f1 = noise_df.pivot_table(index="model", columns="noise", values="macro_f1", aggfunc="mean") * 100
nt.round(2).to_csv(f"{L.RESULTS}/03A_noise_accuracy.csv"); nt_f1.round(2).to_csv(f"{L.RESULTS}/03A_noise_macro_f1.csv")
print("Accuracy (%) by noise std"); display(nt.round(2)); print("Macro-F1 (%) by noise std"); display(nt_f1.round(2))
''',
r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sty = {"XGB": ("tab:blue", "--"), "XGB + noise aug": ("tab:blue", "-"), "MLP": ("tab:orange", "--"), "MLP + noise aug": ("tab:orange", "-")}
for n in nt.index:
    c, ls = sty[n]
    ax[0].plot(nt.columns, nt.loc[n], marker="o", color=c, ls=ls, label=n)
    ax[1].plot(nt_f1.columns, nt_f1.loc[n], marker="o", color=c, ls=ls, label=n)
ax[0].set_title("Accuracy under feature noise"); ax[1].set_title("Macro-F1 under feature noise")
for a in ax: a.set_xlabel("Gaussian noise std"); a.legend()
ax[0].set_ylabel("Accuracy (%)"); ax[1].set_ylabel("Macro-F1 (%)")
plt.tight_layout(); plt.savefig(f"{L.FIGS}/03A_noise_robustness.png", dpi=200); plt.show()
''',
"MD:## B · Calibration (temperature scaling)\n\nECE = expected calibration error (lower is better), NLL = negative "
"log-likelihood, Brier score, AURC = area under the risk-coverage curve (lower is better).",
r'''
cs = calib_df.groupby(["model", "calibration"], sort=False)[["T", "ECE", "NLL", "Brier", "AURC", "accuracy"]].mean()
cs[["ECE", "AURC", "accuracy"]] *= 100
cs = cs.round(3); cs.to_csv(f"{L.RESULTS}/03B_calibration_summary.csv"); cs
''',
r'''
def reliability(ax, P, yy, title):
    conf = P.max(1); corr = P.argmax(1) == yy; bins = np.linspace(0, 1, 11)
    mids, accs, cnt = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0: mids.append((lo + hi) / 2); accs.append(corr[m].mean()); cnt.append(m.sum())
    ax.bar(mids, accs, width=0.09, alpha=0.7, edgecolor="k"); ax.plot([0, 1], [0, 1], "r--")
    ax.set_title(f"{title}\nECE = {L.ece_score(P, yy)*100:.2f}%"); ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
fig, axs = plt.subplots(2, 4, figsize=(16, 7.5))
for j, n in enumerate(configs):
    yy = np.concatenate(store[n]["y"])
    reliability(axs[0, j], np.vstack(store[n]["P"]), yy, f"{n} (raw)")
    reliability(axs[1, j], np.vstack(store[n]["Pcal"]), yy, f"{n} (temp-scaled)")
plt.tight_layout(); plt.savefig(f"{L.FIGS}/03B_reliability_diagrams.png", dpi=200); plt.show()
''',
"MD:## C · Selective prediction (answer only when confident)\n\nRisk-coverage curves: the model answers the most "
"confident `coverage` share of frames; risk = error rate on the answered frames. Also accuracy at fixed coverage.",
r'''
fig, ax = plt.subplots(figsize=(7.5, 4.8)); rows = []
for n in configs:
    yy = np.concatenate(store[n]["y"])
    for tag, key in [("raw", "P"), ("temp-scaled", "Pcal")]:
        cov, risk, aurc = L.risk_coverage(np.vstack(store[n][key]), yy)
        if tag == "temp-scaled":
            ax.plot(cov * 100, (1 - risk) * 100, label=f"{n} (AURC {aurc*100:.2f})")
        row = {"model": n, "probabilities": tag, "AURC(%)": aurc * 100}
        for c in [0.5, 0.7, 0.9, 1.0]:
            row[f"acc@{int(c*100)}% coverage"] = (1 - risk[int(c * len(yy)) - 1]) * 100
        rows.append(row)
ax.set_xlabel("Coverage (% of frames answered)"); ax.set_ylabel("Accuracy on answered frames (%)")
ax.set_title("Selective prediction: accuracy vs coverage"); ax.legend()
plt.tight_layout(); plt.savefig(f"{L.FIGS}/03C_selective_prediction.png", dpi=200); plt.show()
sel = pd.DataFrame(rows).round(2); sel.to_csv(f"{L.RESULTS}/03C_selective_prediction.csv", index=False); sel
''',
]

save("01_models_protocol_imbalance.ipynb", nb1)
save("02_efficiency.ipynb", nb2)
save("03_reliability.ipynb", nb3)
