"""
exp_utils.py - shared, TensorFlow-free helpers for the embroidery experiments.

Contents
    1. Config + environment helpers
    2. Dataset indexing, leakage checks, image statistics
    3. Metrics (everything sklearn can give us + calibration + bootstrap CIs)
    4. Plot style + plot functions (dataset, training, evaluation, comparison)
    5. Reporting helpers that write tables / figures for one run
    6. Cross-run comparison helpers (McNemar etc.)

Expected dataset layout (produced by split_dataset.py):
    <data_dir>/{train,val,test}/<class>/<files>
    originals have NO underscore in the file name, augmented files do
    (e.g. 20u165_sharpen_.jpg belongs to original 20u165).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn import metrics as skm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}   # formats tf.io.decode_image can read
SPLITS = ("train", "val", "test")

# --------------------------------------------------------------------------------------
# 1. Config + environment
# --------------------------------------------------------------------------------------

def make_config(model: str, **overrides) -> dict:
    """Default experiment configuration for a pretrained backbone (ImageNet weights)."""
    cfg = dict(
        model=model,
        run_name=None,                 # defaults to model name
        data_dir="Dataset",
        results_dir="results",
        img_size=224,
        batch_size=32,
        seed=42,
        cache="memory",                # "memory" | "none" | path to a cache file prefix
        train_kinds=["original", "augmented"],   # set ["original"] for the no-augmentation ablation
        use_class_weights=True,
        label_smoothing=0.0,
        online_aug=False,              # extra random flip/rotate/zoom/contrast during training
        head_units=128,
        head_dropout=0.3,
        phases=[
            dict(name="head", epochs=15, lr=1e-3, patience=4, unfreeze="none"),
            dict(name="finetune", epochs=20, lr=3e-5, patience=6, unfreeze=30),
        ],
        n_boot=1000,
        tsne=True,
        gradcam=True,
    )
    cfg.update(overrides)
    if cfg["run_name"] is None:
        cfg["run_name"] = cfg["model"]
    return cfg


def apply_env_overrides(cfg: dict) -> dict:
    """Hooks for automated runs: EXP_DATA_DIR, EXP_RESULTS_DIR, EXP_SMOKE=1 (tiny fast run)."""
    cfg = dict(cfg)
    if os.environ.get("EXP_DATA_DIR"):
        cfg["data_dir"] = os.environ["EXP_DATA_DIR"]
    if os.environ.get("EXP_RESULTS_DIR"):
        cfg["results_dir"] = os.environ["EXP_RESULTS_DIR"]
    if os.environ.get("EXP_SMOKE") == "1":
        cfg.update(img_size=96, batch_size=16, n_boot=50)
        cfg["phases"] = [dict(p, epochs=2, patience=2) for p in cfg["phases"]]
        for p in cfg["phases"]:
            if isinstance(p.get("unfreeze"), int):
                p["unfreeze"] = 10
    return cfg


def run_dir(cfg: dict) -> Path:
    d = Path(cfg["results_dir"]) / cfg["run_name"]
    for sub in ("figures", "tables", "arrays"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def environment_info() -> dict:
    info = dict(
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        python=sys.version.split()[0],
        platform=platform.platform(),
        machine=platform.machine(),
    )
    for mod in ("numpy", "pandas", "sklearn", "matplotlib", "tensorflow", "keras", "PIL"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        import tensorflow as tf
        info["gpus"] = [d.name for d in tf.config.list_physical_devices("GPU")]
    except Exception:
        info["gpus"] = []
    return info


class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, cls=_NpEncoder)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------------------
# 2. Dataset indexing, leakage checks, image statistics
# --------------------------------------------------------------------------------------
_TYPO_FIX = {"addeptive": "adaptive", "gausian": "gaussian", "emboss": "emboss"}


def base_name(stem: str) -> str:
    """'20u165_sharpen_' -> '20u165' ; '20u72' -> '20u72'."""
    return stem.split("_")[0]


def aug_type(stem: str) -> str:
    """'20u341_gausian_blur_0.75' -> 'gaussian_blur' ; originals -> ''. Numeric tokens dropped."""
    if "_" not in stem:
        return ""
    toks = [t for t in stem.split("_", 1)[1].split("_") if t]
    clean = []
    for t in toks:
        try:
            float(t)
            continue
        except ValueError:
            clean.append(_TYPO_FIX.get(t.lower(), t.lower()))
    return "_".join(clean) or "unknown"


def build_index(data_dir) -> pd.DataFrame:
    """Scan <data_dir>/{train,val,test}/<class>/ and return one row per image."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir.resolve()}")
    rows, skipped = [], []
    for split in SPLITS:
        sdir = data_dir / split
        if not sdir.is_dir():
            continue
        for cdir in sorted(p for p in sdir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for f in sorted(cdir.iterdir()):
                if f.name.startswith(".") or not f.is_file():
                    if f.is_file():
                        skipped.append(str(f))
                    continue
                if f.suffix.lower() not in IMG_EXTS:
                    skipped.append(str(f))
                    continue
                stem = f.stem
                rows.append(dict(split=split, **{"class": cdir.name}, path=str(f), filename=f.name,
                                 kind="augmented" if "_" in stem else "original",
                                 base=base_name(stem), aug_type=aug_type(stem)))
    if not rows:
        raise RuntimeError(f"No images found under {data_dir.resolve()}/(train|val|test)/<class>/")
    df = pd.DataFrame(rows)
    names = sorted(df["class"].unique())
    df["label"] = df["class"].map({c: i for i, c in enumerate(names)}).astype(int)
    df.attrs["class_names"] = names
    df.attrs["skipped"] = skipped
    return df


def class_names_of(df) -> list[str]:
    return list(df.attrs.get("class_names") or sorted(df["class"].unique()))


def split_summary(df) -> pd.DataFrame:
    """Counts per class x (split, kind)."""
    t = df.groupby(["class", "split", "kind"]).size().unstack(["split", "kind"], fill_value=0)
    cols = [(s, k) for s in SPLITS for k in ("original", "augmented") if (s, k) in t.columns]
    t = t[cols]
    t.loc["TOTAL"] = t.sum()
    return t


def select_train(df, kinds=("original", "augmented")) -> pd.DataFrame:
    return df[(df.split == "train") & (df.kind.isin(kinds))].reset_index(drop=True)


def leakage_report(df) -> dict:
    """Group-level leakage checks. An original and its augmented copies share (class, base)."""
    keys = {s: set(zip(g["class"], g["base"])) for s, g in df.groupby("split")}
    get = lambda s: keys.get(s, set())
    rep = dict(
        train_val_shared_groups=sorted(get("train") & get("val")),
        train_test_shared_groups=sorted(get("train") & get("test")),
        val_test_shared_groups=sorted(get("val") & get("test")),
        augmented_in_val=int(((df.split == "val") & (df.kind == "augmented")).sum()),
        augmented_in_test=int(((df.split == "test") & (df.kind == "augmented")).sum()),
    )
    tr = df[df.split == "train"]
    tr_orig = set(zip(tr[tr.kind == "original"]["class"], tr[tr.kind == "original"]["base"]))
    aug = tr[tr.kind == "augmented"]
    orphan = [k for k in zip(aug["class"], aug["base"]) if k not in tr_orig]
    rep["train_augmented_without_train_original"] = len(orphan)
    fn = df.groupby(["class", "filename"])["split"].nunique()
    rep["filenames_in_multiple_splits"] = int((fn > 1).sum())
    rep["ok"] = (not rep["train_val_shared_groups"] and not rep["train_test_shared_groups"]
                 and not rep["val_test_shared_groups"] and rep["augmented_in_val"] == 0
                 and rep["augmented_in_test"] == 0 and rep["filenames_in_multiple_splits"] == 0)
    return rep


def md5_file(path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def exact_duplicates(df, workers=8) -> pd.DataFrame:
    """Byte-identical files (any split). Returns one row per file that has a twin."""
    with ThreadPoolExecutor(workers) as ex:
        hashes = list(ex.map(md5_file, df.path))
    d = df.assign(md5=hashes)
    dup = d[d.duplicated("md5", keep=False)].sort_values("md5")
    return dup[["md5", "split", "class", "kind", "filename", "path"]].reset_index(drop=True)


def _dhash(path, size=8):
    try:
        with Image.open(path) as im:
            try:
                im.draft("L", (size * 16, size * 16))
            except Exception:
                pass
            im = im.convert("L").resize((size + 1, size), Image.BILINEAR)
            a = np.asarray(im, dtype=np.int16)
            bits = (a[:, 1:] > a[:, :-1]).ravel()
            return int(np.frombuffer(np.packbits(bits).tobytes(), dtype=">u8")[0])
    except Exception:
        return None


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8), axis=-1).reshape(*x.shape, 64).sum(-1)


def near_duplicates(df, max_dist=3, workers=8) -> pd.DataFrame:
    """Perceptual (dHash) near-duplicates between val/test ORIGINALS and train ORIGINALS.
    Augmented train images are excluded on purpose: they are near-duplicates of their own
    original by design (that relationship is checked by leakage_report)."""
    ev = df[(df.split != "train") & (df.kind == "original")].reset_index(drop=True)
    tr = df[(df.split == "train") & (df.kind == "original")].reset_index(drop=True)
    if ev.empty or tr.empty:
        return pd.DataFrame(columns=["eval_split", "eval_file", "train_file", "class_eval", "class_train", "hamming"])
    with ThreadPoolExecutor(workers) as ex:
        he = list(ex.map(_dhash, ev.path))
        ht = list(ex.map(_dhash, tr.path))
    ok_e = [i for i, h in enumerate(he) if h is not None]
    ok_t = [i for i, h in enumerate(ht) if h is not None]
    A = np.array([he[i] for i in ok_e], dtype=np.uint64)
    B = np.array([ht[i] for i in ok_t], dtype=np.uint64)
    rows = []
    for s in range(0, len(A), 256):
        d = _popcount(A[s:s + 256, None] ^ B[None, :])
        ii, jj = np.nonzero(d <= max_dist)
        for i, j in zip(ii, jj):
            e, t = ev.iloc[ok_e[s + i]], tr.iloc[ok_t[j]]
            rows.append(dict(eval_split=e.split, eval_file=e.path, train_file=t.path,
                             class_eval=e["class"], class_train=t["class"], hamming=int(d[i, j])))
    return pd.DataFrame(rows)


def image_stats(df, workers=8) -> pd.DataFrame:
    """Width/height/file size + coarse colour statistics from a 32x32 thumbnail. Flags unreadable files."""
    def one(path):
        try:
            size_kb = os.path.getsize(path) / 1024
            with Image.open(path) as im:
                w, h = im.size
                fmt = im.format
                try:
                    im.draft("RGB", (64, 64))
                except Exception:
                    pass
                a = np.asarray(im.convert("RGB").resize((32, 32), Image.BILINEAR), dtype=np.float32)
            return dict(width=w, height=h, format=fmt, size_kb=size_kb, readable=True,
                        mean_r=a[..., 0].mean(), mean_g=a[..., 1].mean(), mean_b=a[..., 2].mean(),
                        std_all=a.std(), brightness=a.mean())
        except Exception as e:
            return dict(width=np.nan, height=np.nan, format=None, size_kb=np.nan, readable=False,
                        mean_r=np.nan, mean_g=np.nan, mean_b=np.nan, std_all=np.nan, brightness=np.nan, error=str(e))
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, df.path))
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(res)], axis=1)
    out["aspect"] = out.width / out.height
    return out


def class_weights_balanced(labels, n_classes) -> dict:
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    return {i: float(len(labels) / (n_classes * max(c, 1))) for i, c in enumerate(counts)}


# --------------------------------------------------------------------------------------
# 3. Metrics
# --------------------------------------------------------------------------------------

def _cm_fast(y, p, k):
    return np.bincount(np.asarray(y) * k + np.asarray(p), minlength=k * k).reshape(k, k)


def _div(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def _scalars_from_cm(cm):
    n = cm.sum()
    tp = np.diag(cm).astype(float)
    rs, cs = cm.sum(1).astype(float), cm.sum(0).astype(float)
    rec, prec = _div(tp, rs), _div(tp, cs)
    f1 = _div(2 * prec * rec, prec + rec)
    present = rs > 0
    num = tp.sum() * n - (cs * rs).sum()
    den = np.sqrt(max(n ** 2 - (cs ** 2).sum(), 0)) * np.sqrt(max(n ** 2 - (rs ** 2).sum(), 0))
    return dict(accuracy=tp.sum() / n, balanced_accuracy=rec[present].mean(), f1_macro=f1.mean(),
                precision_macro=prec.mean(), recall_macro=rec.mean(), mcc=(num / den) if den > 0 else 0.0)


def calibration_stats(conf, correct, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows, ece, mce = [], 0.0, 0.0
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            rows.append(dict(lo=edges[b], hi=edges[b + 1], n=0, acc=np.nan, conf=np.nan))
            continue
        acc, cf = float(correct[m].mean()), float(conf[m].mean())
        ece += n / len(conf) * abs(acc - cf)
        mce = max(mce, abs(acc - cf))
        rows.append(dict(lo=edges[b], hi=edges[b + 1], n=n, acc=acc, conf=cf))
    return dict(ece=float(ece), mce=float(mce), bins=pd.DataFrame(rows))


def full_metrics(y_true, probs, class_names, n_boot=1000, seed=0, ece_bins=15) -> dict:
    """Every metric we can think of for a multiclass softmax classifier.

    Returns dict(summary: dict, per_class: DataFrame, cm: ndarray, roc: dict, pr: dict, calib: dict)."""
    y = np.asarray(y_true, int)
    k = len(class_names)
    P = np.clip(np.asarray(probs, float), 1e-12, 1.0)
    P = P / P.sum(1, keepdims=True)
    pred = P.argmax(1)
    conf = P.max(1)
    correct = pred == y
    cm = _cm_fast(y, pred, k)
    s = _scalars_from_cm(cm)
    n = len(y)
    Y = np.eye(k)[y]

    summ = dict(n=n, **s)
    summ["top2_accuracy"] = float(skm.top_k_accuracy_score(y, P, k=min(2, k), labels=np.arange(k))) if k > 2 else 1.0
    summ["top3_accuracy"] = float(skm.top_k_accuracy_score(y, P, k=min(3, k), labels=np.arange(k))) if k > 3 else 1.0
    for avg in ("weighted", "micro"):
        pr_, rc_, f_, _ = skm.precision_recall_fscore_support(y, pred, labels=np.arange(k), average=avg, zero_division=0)
        summ[f"precision_{avg}"], summ[f"recall_{avg}"], summ[f"f1_{avg}"] = float(pr_), float(rc_), float(f_)
    summ["jaccard_macro"] = float(skm.jaccard_score(y, pred, labels=np.arange(k), average="macro", zero_division=0))
    summ["jaccard_weighted"] = float(skm.jaccard_score(y, pred, labels=np.arange(k), average="weighted", zero_division=0))
    summ["cohen_kappa"] = float(skm.cohen_kappa_score(y, pred))
    summ["cohen_kappa_quadratic"] = float(skm.cohen_kappa_score(y, pred, weights="quadratic"))
    summ["hamming_loss"] = float(skm.hamming_loss(y, pred))
    summ["log_loss"] = float(skm.log_loss(y, P, labels=np.arange(k)))
    summ["brier_score"] = float(((P - Y) ** 2).sum(1).mean())
    ent = -(P * np.log(P)).sum(1)
    summ["mean_entropy"] = float(ent.mean())
    cal = calibration_stats(conf, correct, ece_bins)
    summ["ece"], summ["mce"] = cal["ece"], cal["mce"]
    summ["mean_confidence"] = float(conf.mean())
    summ["mean_confidence_correct"] = float(conf[correct].mean()) if correct.any() else np.nan
    summ["mean_confidence_wrong"] = float(conf[~correct].mean()) if (~correct).any() else np.nan
    summ["overconfidence_gap"] = float(conf.mean() - correct.mean())

    # --- per class
    tp = np.diag(cm).astype(float)
    rs, cs = cm.sum(1).astype(float), cm.sum(0).astype(float)
    fp, fn = cs - tp, rs - tp
    tn = n - tp - fp - fn
    roc, prc, aucs, aps = {}, {}, [], []
    for c in range(k):
        try:
            fpr, tpr, _ = skm.roc_curve(Y[:, c], P[:, c])
            auc = float(skm.roc_auc_score(Y[:, c], P[:, c]))
            roc[c] = (fpr, tpr, auc)
        except ValueError:
            auc = np.nan
        try:
            p_, r_, _ = skm.precision_recall_curve(Y[:, c], P[:, c])
            ap = float(skm.average_precision_score(Y[:, c], P[:, c]))
            prc[c] = (p_, r_, ap)
        except ValueError:
            ap = np.nan
        aucs.append(auc)
        aps.append(ap)
    prec, rec = _div(tp, cs), _div(tp, rs)
    pc = pd.DataFrame(dict(
        class_=class_names, support=rs.astype(int), predicted=cs.astype(int),
        precision=prec, recall_sensitivity=rec, f1=_div(2 * prec * rec, prec + rec),
        specificity=_div(tn, tn + fp), npv=_div(tn, tn + fn), fpr=_div(fp, fp + tn), fnr=_div(fn, fn + tp),
        jaccard=_div(tp, tp + fp + fn), roc_auc=aucs, avg_precision=aps,
        mean_prob_true_class=[float(P[y == c, c].mean()) if (y == c).any() else np.nan for c in range(k)],
        mean_conf_when_correct=[float(conf[(y == c) & correct].mean()) if ((y == c) & correct).any() else np.nan for c in range(k)],
        tp=tp.astype(int), fp=fp.astype(int), fn=fn.astype(int), tn=tn.astype(int)))
    pc = pc.rename(columns={"class_": "class"})
    summ["roc_auc_macro_ovr"] = float(np.nanmean(aucs))
    summ["roc_auc_weighted_ovr"] = float(np.nansum(np.array(aucs) * rs) / rs[~np.isnan(aucs)].sum()) if rs.sum() else np.nan
    summ["avg_precision_macro"] = float(np.nanmean(aps))
    fpr_m, tpr_m, _ = skm.roc_curve(Y.ravel(), P.ravel())
    summ["roc_auc_micro"] = float(skm.auc(fpr_m, tpr_m))
    roc["micro"] = (fpr_m, tpr_m, summ["roc_auc_micro"])
    summ["specificity_macro"] = float(pc.specificity.mean())
    summ["npv_macro"] = float(pc.npv.mean())
    summ["fpr_macro"] = float(pc.fpr.mean())
    summ["fnr_macro"] = float(pc.fnr.mean())

    # --- bootstrap 95% CIs (resampling images; fast, works from the confusion matrix)
    if n_boot and n_boot > 0:
        rng = np.random.default_rng(seed)
        boots = {m: [] for m in ("accuracy", "balanced_accuracy", "f1_macro", "mcc")}
        for _ in range(n_boot):
            ii = rng.integers(0, n, n)
            sb = _scalars_from_cm(_cm_fast(y[ii], pred[ii], k))
            for m in boots:
                boots[m].append(sb[m])
        for m, v in boots.items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            summ[f"{m}_ci_lo"], summ[f"{m}_ci_hi"] = float(lo), float(hi)
    return dict(summary=summ, per_class=pc, cm=cm, roc=roc, pr=prc, calib=cal)


def predictions_frame(df_split, probs, class_names) -> pd.DataFrame:
    P = np.asarray(probs, float)
    order = np.argsort(-P, 1)
    out = df_split[["split", "path", "filename", "kind", "class", "label"]].reset_index(drop=True).copy()
    out = out.rename(columns={"class": "true_class", "label": "true_label"})
    out["pred_label"] = order[:, 0]
    out["pred_class"] = [class_names[i] for i in order[:, 0]]
    out["correct"] = out.pred_label == out.true_label
    out["confidence"] = P.max(1)
    out["margin_top1_top2"] = P[np.arange(len(P)), order[:, 0]] - P[np.arange(len(P)), order[:, 1]]
    out["entropy"] = -(np.clip(P, 1e-12, 1) * np.log(np.clip(P, 1e-12, 1))).sum(1)
    for i, c in enumerate(class_names):
        out[f"p_{c}"] = P[:, i]
    return out


def mcnemar_test(correct_a, correct_b) -> dict:
    """Exact McNemar test on paired per-image correctness."""
    from scipy.stats import binomtest
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if n10 + n01 == 0 else float(binomtest(n10, n10 + n01, 0.5).pvalue)
    return dict(a_only_correct=n10, b_only_correct=n01, p_value=p)


def holm_correct(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


# --------------------------------------------------------------------------------------
# 4. Plot style + plots
# --------------------------------------------------------------------------------------
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ_RAMP = ["#e8f1fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"


def set_style():
    matplotlib.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 10, "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


set_style()


def class_colors(k):
    return [PALETTE[i % len(PALETTE)] for i in range(k)]


def savefig(fig, path=None, show=True):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plt.show()
    plt.close(fig)


def _heat(ax, M, labels_x, labels_y, fmt, cmap=SEQ_CMAP, vmin=None, vmax=None, title=None, xlabel=None, ylabel=None, light_high=False):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(labels_x)))
    ax.set_yticks(range(len(labels_y)))
    ax.set_xticklabels(labels_x, rotation=40, ha="right")
    ax.set_yticklabels(labels_y)
    ax.grid(False)
    lo, hi = (np.nanmin(M) if vmin is None else vmin), (np.nanmax(M) if vmax is None else vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            frac = (v - lo) / (hi - lo + 1e-12)
            dark_bg = (frac < 0.45) if light_high else (frac > 0.55)
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8.5, color="white" if dark_bg else INK)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return im


# ---------- dataset plots ----------

def plot_split_distribution(df, path=None, show=True):
    names = class_names_of(df)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, split in zip(axes, SPLITS):
        sub = df[df.split == split]
        o = sub[sub.kind == "original"].groupby("class").size().reindex(names, fill_value=0)
        a = sub[sub.kind == "augmented"].groupby("class").size().reindex(names, fill_value=0)
        x = np.arange(len(names))
        ax.bar(x, o.values, color=PALETTE[0], label="original", width=0.65)
        ax.bar(x, a.values, bottom=o.values, color=PALETTE[1], label="augmented", width=0.65,
               edgecolor=SURFACE, linewidth=2)
        for xi, (ov, av) in enumerate(zip(o.values, a.values)):
            ax.text(xi, ov + av, f"{ov + av}", ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_title(f"{split}  (n={len(sub)})")
        ax.set_ylim(0, max(1, (o.values + a.values).max()) * 1.15)
        ax.set_ylabel("images")
        ax.grid(axis="x", visible=False)
    axes[0].legend()
    fig.suptitle("Images per class, split and kind", x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    savefig(fig, path, show)


def plot_class_balance(df, path=None, show=True):
    """Class share per split - shows whether val/test are representative of train."""
    names = class_names_of(df)
    shares = pd.DataFrame({s: df[df.split == s].groupby("class").size().reindex(names, fill_value=0) for s in SPLITS if (df.split == s).any()})
    shares = shares / shares.sum()
    fig, ax = plt.subplots(figsize=(8.5, 4))
    w = 0.8 / shares.shape[1]
    for i, s in enumerate(shares.columns):
        ax.bar(np.arange(len(names)) + i * w - 0.4 + w / 2, shares[s].values * 100, w, label=s, color=PALETTE[i])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("% of split")
    ax.set_title("Class share by split")
    ax.grid(axis="x", visible=False)
    ax.legend()
    savefig(fig, path, show)


def plot_aug_types(df, path=None, show=True):
    names = class_names_of(df)
    aug = df[df.kind == "augmented"]
    if aug.empty:
        return
    t = aug.groupby(["aug_type", "class"]).size().unstack(fill_value=0).reindex(columns=names, fill_value=0)
    t = t.loc[t.sum(1).sort_values(ascending=True).index]
    fig, ax = plt.subplots(figsize=(1.2 * len(names) + 3, 0.38 * len(t) + 2))
    _heat(ax, t.values.astype(float), names, list(t.index), lambda v: f"{int(v)}",
          title="Augmentation types per class (train)", ylabel="augmentation")
    savefig(fig, path, show)


def plot_gallery(df, per_class=8, kind="original", split="train", seed=0, thumb=160, path=None, show=True):
    names = class_names_of(df)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(names), per_class, figsize=(per_class * 1.5, len(names) * 1.6), squeeze=False)
    for r, c in enumerate(names):
        sub = df[(df["class"] == c) & (df.kind == kind) & (df.split == split)]
        pick = sub.iloc[rng.permutation(len(sub))[:per_class]] if len(sub) else sub
        for j in range(per_class):
            ax = axes[r, j]
            ax.axis("off")
            if j < len(pick):
                with Image.open(pick.iloc[j].path) as im:
                    ax.imshow(im.convert("RGB").resize((thumb, thumb)))
        axes[r, 0].text(-0.08, 0.5, c, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=11, fontweight="bold")
    fig.suptitle(f"Random {kind} images ({split})", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    savefig(fig, path, show)


def plot_augmentation_siblings(df, seed=0, max_cols=8, thumb=160, path=None, show=True):
    """One original per class (that has augmented copies) next to its augmented versions."""
    names = class_names_of(df)
    tr = df[df.split == "train"]
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(names), max_cols, figsize=(max_cols * 1.6, len(names) * 1.85), squeeze=False)
    for r, c in enumerate(names):
        for ax in axes[r]:
            ax.axis("off")
        sub = tr[tr["class"] == c]
        bases = sub[sub.kind == "augmented"].groupby("base").size()
        bases = bases[bases.index.isin(sub[sub.kind == "original"].base)]
        if bases.empty:
            continue
        b = bases.index[rng.integers(len(bases))]
        grp = pd.concat([sub[(sub.base == b) & (sub.kind == "original")], sub[(sub.base == b) & (sub.kind == "augmented")]]).head(max_cols)
        for j, (_, row) in enumerate(grp.iterrows()):
            with Image.open(row.path) as im:
                axes[r, j].imshow(im.convert("RGB").resize((thumb, thumb)))
            axes[r, j].set_title("original" if row.kind == "original" else row.aug_type[:16], fontsize=7.5, color=INK2)
        axes[r, 0].text(-0.08, 0.5, c, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=11, fontweight="bold")
    fig.suptitle("An original and its augmented copies (all copies stay in the same split)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    savefig(fig, path, show)


def plot_image_stats(stats, path=None, show=True):
    names = class_names_of(stats)
    cols = class_colors(len(names))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    ax = axes[0, 0]
    for c, col in zip(names, cols):
        s = stats[stats["class"] == c]
        ax.scatter(s.width, s.height, s=10, alpha=0.55, color=col, label=c, edgecolor="none")
    ax.set_xlabel("width (px)")
    ax.set_ylabel("height (px)")
    ax.set_title("Image dimensions")
    ax.legend(markerscale=2)
    axes[0, 1].hist(stats.size_kb.dropna(), bins=40, color=PALETTE[0])
    axes[0, 1].set_title("File size")
    axes[0, 1].set_xlabel("KB")
    axes[0, 1].set_ylabel("images")
    axes[0, 2].hist(stats.aspect.dropna(), bins=40, color=PALETTE[2])
    axes[0, 2].set_title("Aspect ratio (w/h)  - resizing squashes non-square images")
    axes[0, 2].set_xlabel("w / h")
    for ax, (col, ttl) in zip(axes[1, :2], [("brightness", "Mean brightness per class"), ("std_all", "Pixel std (contrast) per class")]):
        data = [stats[stats["class"] == c][col].dropna().values for c in names]
        bp = ax.boxplot(data, patch_artist=True, tick_labels=names, widths=0.6, medianprops=dict(color=INK))
        for patch, col_ in zip(bp["boxes"], cols):
            patch.set_facecolor(col_)
            patch.set_alpha(0.75)
        ax.set_title(ttl)
    ax = axes[1, 2]
    sp = [s for s in SPLITS if (stats.split == s).any()]
    w = 0.8 / 3
    for i, ch in enumerate(["mean_r", "mean_g", "mean_b"]):
        ax.bar(np.arange(len(sp)) + i * w - 0.4 + w / 2, [stats[stats.split == s][ch].mean() for s in sp], w,
               color=["#e34948", "#008300", "#2a78d6"][i], label=ch[-1].upper())
    ax.set_xticks(range(len(sp)))
    ax.set_xticklabels(sp)
    ax.set_title("Mean channel value per split (distribution shift check)")
    ax.legend()
    fig.tight_layout()
    savefig(fig, path, show)


# ---------- training plots ----------

def plot_history(hist: pd.DataFrame, title="", path=None, show=True):
    """hist columns: loss, val_loss, acc, val_acc, f1_macro, val_f1_macro, auc, val_auc, top2, val_top2, lr, epoch_time, phase."""
    ep = np.arange(1, len(hist) + 1)
    panels = [
        ("Loss", [("loss", "train"), ("val_loss", "val")]),
        ("Accuracy", [("acc", "train"), ("val_acc", "val")]),
        ("Macro F1", [("f1_macro", "train"), ("val_f1_macro", "val")]),
        ("AUC (micro)", [("auc", "train"), ("val_auc", "val")]),
        ("Top-2 accuracy", [("top2", "train"), ("val_top2", "val")]),
        ("Generalisation gap (train - val)", [("gap_acc", "accuracy"), ("gap_f1", "macro F1")]),
        ("Learning rate", [("lr", "lr")]),
        ("Epoch time (s)", [("epoch_time", "seconds")]),
    ]
    h = hist.copy()
    if {"acc", "val_acc"} <= set(h):
        h["gap_acc"] = h.acc - h.val_acc
    if {"f1_macro", "val_f1_macro"} <= set(h):
        h["gap_f1"] = h.f1_macro - h.val_f1_macro
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
    bounds = []
    if "phase" in h:
        ph = h["phase"].values
        bounds = [(i + 1, ph[i]) for i in range(len(ph)) if i == 0 or ph[i] != ph[i - 1]]
    for ax, (ttl, series) in zip(axes.ravel(), panels):
        drawn = False
        for j, (key, lab) in enumerate(series):
            if key in h and h[key].notna().any():
                ax.plot(ep, h[key].values, color=PALETTE[j], label=lab, marker="o", markersize=3)
                drawn = True
        ax.set_title(ttl)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        if ttl != "Learning rate":
            ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        if not drawn:
            ax.axis("off")
            continue
        if ttl == "Learning rate":
            ax.set_yscale("log")
        if ttl.startswith("Generalisation"):
            ax.axhline(0, color=MUTED, lw=1)
        for b, name in bounds[1:]:
            ax.axvline(b - 0.5, color=MUTED, ls="--", lw=1)
        if len(series) > 1:
            ax.legend()
    if bounds:
        for b, name in bounds:
            axes[0, 0].text(b - 0.4, axes[0, 0].get_ylim()[1], name, fontsize=8, color=INK2, va="top")
    if "best_epoch_global" in hist.attrs:
        axes[0, 0].axvline(hist.attrs["best_epoch_global"], color=PALETTE[2], lw=1.5, ls=":")
    fig.suptitle(f"{title} - training history", x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    savefig(fig, path, show)


# ---------- evaluation plots ----------

def plot_confusion(cm, class_names, title="", path=None, show=True):
    cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    fig, axes = plt.subplots(1, 2, figsize=(5.4 * 2 + 1, 5.2))
    _heat(axes[0], cm.astype(float), class_names, class_names, lambda v: f"{int(v)}", title="Counts", xlabel="predicted", ylabel="true")
    _heat(axes[1], cmn, class_names, class_names, lambda v: f"{v:.2f}", vmin=0, vmax=1, title="Row-normalised (recall)", xlabel="predicted", ylabel="true")
    fig.suptitle(f"{title} - confusion matrix", x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    savefig(fig, path, show)


def plot_per_class(pc, title="", path=None, show=True):
    names = list(pc["class"])
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(names) + 2), 4.5))
    for i, (col, lab) in enumerate([("precision", "precision"), ("recall_sensitivity", "recall"), ("f1", "F1")]):
        ax.bar(x + (i - 1) * w, pc[col].values, w, label=lab, color=PALETTE[i], edgecolor=SURFACE, linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(n={s})" for n, s in zip(names, pc.support)])
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{title} - per-class precision / recall / F1")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="lower right")
    savefig(fig, path, show)


def plot_roc(roc, class_names, title="", path=None, show=True):
    cols = class_colors(len(class_names))
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for c, name in enumerate(class_names):
        if c in roc:
            fpr, tpr, auc = roc[c]
            ax.plot(fpr, tpr, color=cols[c], label=f"{name}  AUC={auc:.3f}")
    if "micro" in roc:
        fpr, tpr, auc = roc["micro"]
        ax.plot(fpr, tpr, color=INK2, ls="--", lw=1.6, label=f"micro-avg  AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(f"{title} - ROC (one-vs-rest)")
    ax.legend(loc="lower right")
    savefig(fig, path, show)


def plot_pr(pr, class_names, prevalence, title="", path=None, show=True):
    cols = class_colors(len(class_names))
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for c, name in enumerate(class_names):
        if c in pr:
            p, r, ap = pr[c]
            ax.plot(r, p, color=cols[c], label=f"{name}  AP={ap:.3f}")
            ax.axhline(prevalence[c], color=cols[c], lw=0.8, ls=":", alpha=0.8)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{title} - precision-recall (dotted = chance level)")
    ax.legend(loc="lower left")
    savefig(fig, path, show)


def plot_calibration(calib, conf, correct, title="", path=None, show=True):
    b = calib["bins"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    mid = (b.lo + b.hi) / 2
    ok = b.n > 0
    ax.plot([0, 1], [0, 1], color=MUTED, ls=":", label="perfect calibration")
    ax.bar(mid[ok], b.acc[ok], width=(b.hi - b.lo)[ok] * 0.9, color=PALETTE[0], alpha=0.85, label="accuracy in bin")
    ax.plot(b.conf[ok], b.acc[ok], "o", color=PALETTE[1], markersize=4, label="mean confidence")
    ax.set_xlabel("confidence (top-1 probability)")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Reliability  (ECE={calib['ece']:.3f}, MCE={calib['mce']:.3f})")
    ax.legend(loc="upper left")
    ax = axes[1]
    bins = np.linspace(0, 1, 21)
    ax.hist(conf[correct], bins=bins, color=PALETTE[0], alpha=0.8, label=f"correct (n={int(correct.sum())})")
    ax.hist(conf[~correct], bins=bins, color=PALETTE[1], alpha=0.8, label=f"wrong (n={int((~correct).sum())})")
    ax.set_xlabel("confidence")
    ax.set_ylabel("images")
    ax.set_title("Confidence distribution")
    ax.legend()
    fig.suptitle(f"{title} - calibration", x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    savefig(fig, path, show)


def plot_confidence_by_class(preds, class_names, title="", path=None, show=True):
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(class_names) + 3), 4.5))
    pos = np.arange(len(class_names))
    for off, ok, col, lab in [(-0.18, True, PALETTE[0], "correct"), (0.18, False, PALETTE[1], "wrong")]:
        data = [preds[(preds.true_class == c) & (preds.correct == ok)].confidence.values for c in class_names]
        data_ = [d if len(d) else np.array([np.nan]) for d in data]
        bp = ax.boxplot(data_, positions=pos + off, widths=0.3, patch_artist=True, medianprops=dict(color=INK), showfliers=False)
        for p in bp["boxes"]:
            p.set_facecolor(col)
            p.set_alpha(0.8)
        ax.plot([], [], color=col, lw=6, label=lab)
    ax.set_xticks(pos)
    ax.set_xticklabels(class_names)
    ax.set_ylabel("top-1 confidence")
    ax.set_title(f"{title} - confidence by true class")
    ax.legend()
    savefig(fig, path, show)


def plot_mean_prob_matrix(preds, class_names, title="", path=None, show=True):
    k = len(class_names)
    M = np.vstack([preds[preds.true_class == c][[f"p_{n}" for n in class_names]].mean().values if (preds.true_class == c).any() else np.full(k, np.nan) for c in class_names])
    fig, ax = plt.subplots(figsize=(6, 5.2))
    _heat(ax, M, class_names, class_names, lambda v: f"{v:.2f}", vmin=0, vmax=1, title=f"{title} - mean predicted probability", xlabel="predicted class", ylabel="true class")
    savefig(fig, path, show)


def plot_top_confusions(cm, class_names, top=10, title="", path=None, show=True):
    pairs = [(cm[i, j], class_names[i], class_names[j]) for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    pairs = sorted(pairs, reverse=True)[:top]
    if not pairs:
        return
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(pairs) + 1.4))
    labels = [f"{t}  →  {p}" for _, t, p in pairs][::-1]
    vals = [v for v, _, _ in pairs][::-1]
    ax.barh(labels, vals, color=PALETTE[1], height=0.65)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v}", va="center", fontsize=9, color=INK2)
    ax.set_xlabel("images")
    ax.set_title(f"{title} - most frequent confusions (true → predicted)")
    ax.grid(axis="y", visible=False)
    savefig(fig, path, show)


def plot_misclassified(preds, n=24, thumb=170, title="", path=None, show=True, correct=False):
    """Grid of the most confident WRONG predictions (or, with correct=True, least confident correct ones)."""
    sel = preds[preds.correct] .sort_values("confidence") if correct else preds[~preds.correct].sort_values("confidence", ascending=False)
    sel = sel.head(n)
    if sel.empty:
        return
    cols = min(8, len(sel))
    rows = int(np.ceil(len(sel) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.25), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), sel.iterrows()):
        with Image.open(r.path) as im:
            ax.imshow(im.convert("RGB").resize((thumb, thumb)))
        ax.set_title(f"true: {r.true_class}\npred: {r.pred_class} ({r.confidence:.2f})", fontsize=8,
                     color=INK if r.correct else PALETTE[7])
    kind = "least-confident correct" if correct else "most confident wrong"
    fig.suptitle(f"{title} - {kind} predictions", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    savefig(fig, path, show)


def plot_embedding(xy, y, correct, class_names, title="", path=None, show=True):
    cols = class_colors(len(class_names))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    ax = axes[0]
    for c, name in enumerate(class_names):
        m = y == c
        ax.scatter(xy[m, 0], xy[m, 1], s=16, color=cols[c], alpha=0.8, label=name, edgecolor=SURFACE, linewidth=0.4)
    ax.set_title("coloured by true class")
    ax.legend(markerscale=1.6)
    ax = axes[1]
    ax.scatter(xy[correct, 0], xy[correct, 1], s=14, color=PALETTE[0], alpha=0.55, label="correct", edgecolor="none")
    ax.scatter(xy[~correct, 0], xy[~correct, 1], s=26, color=PALETTE[1], alpha=0.95, label="wrong", edgecolor=SURFACE, linewidth=0.6)
    ax.set_title("coloured by prediction outcome")
    ax.legend(markerscale=1.6)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle(f"{title} - t-SNE of penultimate (GAP) features", x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    savefig(fig, path, show)


def embedding_quality(emb, y) -> dict:
    out = {}
    try:
        out["silhouette"] = float(skm.silhouette_score(emb, y))
        out["davies_bouldin"] = float(skm.davies_bouldin_score(emb, y))
        out["calinski_harabasz"] = float(skm.calinski_harabasz_score(emb, y))
    except Exception:
        pass
    return out


def tsne_2d(emb, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    x = emb
    if x.shape[1] > 50:
        x = PCA(n_components=min(50, x.shape[0] - 1), random_state=seed).fit_transform(x)
    perp = float(max(2, min(30, (len(x) - 1) / 3)))
    return TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=seed).fit_transform(x)


# --------------------------------------------------------------------------------------
# 5. Per-run reporting
# --------------------------------------------------------------------------------------

def metrics_table(m: dict) -> pd.DataFrame:
    s = m["summary"]
    rows = [(k, v) for k, v in s.items() if not k.endswith(("_ci_lo", "_ci_hi"))]
    t = pd.DataFrame(rows, columns=["metric", "value"])
    for mname in ("accuracy", "balanced_accuracy", "f1_macro", "mcc"):
        if f"{mname}_ci_lo" in s:
            t.loc[t.metric == mname, "95% CI"] = f"[{s[f'{mname}_ci_lo']:.4f}, {s[f'{mname}_ci_hi']:.4f}]"
    return t


def run_split_report(df_split, probs, class_names, rdir, tag, n_boot=1000, show=True, seed=0, n_mis=24):
    """Compute every metric for one split, save tables/figures under rdir, return (metrics, predictions)."""
    rdir = Path(rdir)
    tables, figs = rdir / "tables", rdir / "figures"
    arrays = rdir / "arrays"
    for d in (tables, figs, arrays):
        d.mkdir(parents=True, exist_ok=True)
    y = df_split.label.values
    m = full_metrics(y, probs, class_names, n_boot=n_boot, seed=seed)
    preds = predictions_frame(df_split, probs, class_names)
    np.save(arrays / f"{tag}_probs.npy", np.asarray(probs, np.float32))
    preds.to_csv(tables / f"{tag}_predictions.csv", index=False)
    m["per_class"].to_csv(tables / f"{tag}_per_class.csv", index=False)
    pd.DataFrame(m["cm"], index=class_names, columns=class_names).to_csv(tables / f"{tag}_confusion_matrix.csv")
    save_json(m["summary"], tables / f"{tag}_summary.json")
    metrics_table(m).to_csv(tables / f"{tag}_summary.csv", index=False)
    with open(tables / f"{tag}_classification_report.txt", "w") as f:
        f.write(skm.classification_report(y, preds.pred_label, labels=range(len(class_names)), target_names=class_names, digits=4, zero_division=0))
    ttl = f"{tag}"
    plot_confusion(m["cm"], class_names, ttl, figs / f"{tag}_confusion.png", show)
    plot_per_class(m["per_class"], ttl, figs / f"{tag}_per_class.png", show)
    plot_roc(m["roc"], class_names, ttl, figs / f"{tag}_roc.png", show)
    prev = np.bincount(y, minlength=len(class_names)) / len(y)
    plot_pr(m["pr"], class_names, prev, ttl, figs / f"{tag}_pr.png", show)
    plot_calibration(m["calib"], preds.confidence.values, preds.correct.values, ttl, figs / f"{tag}_calibration.png", show)
    plot_confidence_by_class(preds, class_names, ttl, figs / f"{tag}_confidence_by_class.png", show)
    plot_mean_prob_matrix(preds, class_names, ttl, figs / f"{tag}_mean_prob_matrix.png", show)
    plot_top_confusions(m["cm"], class_names, 10, ttl, figs / f"{tag}_top_confusions.png", show)
    plot_misclassified(preds, n_mis, title=ttl, path=figs / f"{tag}_misclassified.png", show=show)
    return m, preds


# --------------------------------------------------------------------------------------
# 6. Cross-run comparison
# --------------------------------------------------------------------------------------

def load_runs(results_dir, split="test") -> dict:
    """Load every finished run (folders with tables/<split>_summary.json)."""
    runs = {}
    for d in sorted(Path(results_dir).iterdir()):
        sj = d / "tables" / f"{split}_summary.json"
        if not sj.exists():
            continue
        r = dict(dir=d, summary=load_json(sj), per_class=pd.read_csv(d / "tables" / f"{split}_per_class.csv"),
                 preds=pd.read_csv(d / "tables" / f"{split}_predictions.csv"))
        for name, fn in [("history", "history.csv")]:
            if (d / fn).exists():
                r[name] = pd.read_csv(d / fn)
        for name, fn in [("efficiency", "efficiency.json"), ("config", "config.json"), ("training", "training_summary.json")]:
            if (d / fn).exists():
                r[name] = load_json(d / fn)
        if (d / "arrays" / f"{split}_probs.npy").exists():
            r["probs"] = np.load(d / "arrays" / f"{split}_probs.npy")
        runs[d.name] = r
    return runs


def comparison_table(runs: dict) -> pd.DataFrame:
    rows = []
    for name, r in runs.items():
        s, e, t = r["summary"], r.get("efficiency", {}), r.get("training", {})
        rows.append(dict(
            model=name, accuracy=s["accuracy"], acc_ci_lo=s.get("accuracy_ci_lo"), acc_ci_hi=s.get("accuracy_ci_hi"),
            balanced_acc=s["balanced_accuracy"], f1_macro=s["f1_macro"], f1_ci_lo=s.get("f1_macro_ci_lo"), f1_ci_hi=s.get("f1_macro_ci_hi"),
            f1_weighted=s["f1_weighted"], precision_macro=s["precision_macro"], recall_macro=s["recall_macro"],
            mcc=s["mcc"], kappa=s["cohen_kappa"], roc_auc_macro=s["roc_auc_macro_ovr"], ap_macro=s["avg_precision_macro"],
            top2=s["top2_accuracy"], log_loss=s["log_loss"], brier=s["brier_score"], ece=s["ece"],
            params_M=(e.get("params_total", np.nan) or np.nan) / 1e6, size_MB=e.get("model_size_mb"),
            latency_ms_bs1=e.get("latency_ms_bs1_mean"), throughput_img_s=e.get("throughput_img_per_s"),
            gflops=e.get("gflops"), train_minutes=(t.get("total_train_seconds", np.nan) or np.nan) / 60,
            epochs_run=t.get("epochs_run")))
    return pd.DataFrame(rows).set_index("model")


def plot_metric_bars(tbl, metrics=("accuracy", "balanced_acc", "f1_macro", "mcc", "roc_auc_macro", "ap_macro"), path=None, show=True):
    names = list(tbl.index)
    x = np.arange(len(metrics))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(max(9, 1.9 * len(metrics) + 2), 4.8))
    for i, n in enumerate(names):
        vals = tbl.loc[n, list(metrics)].values.astype(float)
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=n, color=PALETTE[i % len(PALETTE)], edgecolor=SURFACE, linewidth=1.2)
        if "accuracy" in metrics and tbl.loc[n].get("acc_ci_lo") is not None:
            j = list(metrics).index("accuracy")
            ax.errorbar(x[j] + i * w - 0.4 + w / 2, vals[j], yerr=[[vals[j] - tbl.loc[n, "acc_ci_lo"]], [tbl.loc[n, "acc_ci_hi"] - vals[j]]], color=INK2, capsize=3, lw=1.2)
        if "f1_macro" in metrics and tbl.loc[n].get("f1_ci_lo") is not None:
            j = list(metrics).index("f1_macro")
            ax.errorbar(x[j] + i * w - 0.4 + w / 2, vals[j], yerr=[[vals[j] - tbl.loc[n, "f1_ci_lo"]], [tbl.loc[n, "f1_ci_hi"] - vals[j]]], color=INK2, capsize=3, lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    lo = np.nanmin(tbl[list(metrics)].values)
    ax.set_ylim(max(0, lo - 0.1), 1.02)
    ax.set_title("Test-set performance (error bars: bootstrap 95% CI)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=min(len(names), 6), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    savefig(fig, path, show)


def plot_f1_heatmap(runs, class_names, path=None, show=True):
    M = np.vstack([r["per_class"].set_index("class").reindex(class_names)["f1"].values for r in runs.values()])
    fig, ax = plt.subplots(figsize=(1.3 * len(class_names) + 3, 0.6 * len(runs) + 2))
    _heat(ax, M, class_names, list(runs), lambda v: f"{v:.2f}", vmin=max(0, np.nanmin(M) - 0.05), vmax=1, title="Per-class F1 (test)")
    savefig(fig, path, show)


def plot_roc_overlay(runs, y_true, path=None, show=True):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for i, (n, r) in enumerate(runs.items()):
        if "probs" not in r:
            continue
        Y = np.eye(r["probs"].shape[1])[y_true]
        fpr, tpr, _ = skm.roc_curve(Y.ravel(), r["probs"].ravel())
        ax.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], label=f"{n}  micro AUC={skm.auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("Micro-averaged ROC (test)")
    ax.legend(loc="lower right")
    savefig(fig, path, show)


def plot_curves_overlay(runs, key="val_loss", ylabel=None, path=None, show=True):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (n, r) in enumerate(runs.items()):
        h = r.get("history")
        if h is not None and key in h:
            ax.plot(np.arange(1, len(h) + 1), h[key], color=PALETTE[i % len(PALETTE)], label=n)
    ax.set_xlabel("epoch (phases concatenated)")
    ax.set_ylabel(ylabel or key)
    ax.set_title(f"{key} by epoch")
    ax.legend()
    savefig(fig, path, show)


def plot_efficiency_scatter(tbl, x="latency_ms_bs1", y="f1_macro", size="params_M", path=None, show=True):
    t = tbl.dropna(subset=[x, y])
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 5))
    for i, (n, r) in enumerate(t.iterrows()):
        s = 60 + 12 * (r[size] if size in r and not np.isnan(r[size]) else 5)
        ax.scatter(r[x], r[y], s=s, color=PALETTE[list(tbl.index).index(n) % len(PALETTE)], edgecolor=SURFACE, linewidth=2, alpha=0.95, label=n)
        ax.annotate(n, (r[x], r[y]), textcoords="offset points", xytext=(8, 6), fontsize=9, color=INK2)
    ax.set_xlabel({"latency_ms_bs1": "latency per image, batch=1 (ms)", "params_M": "parameters (M)"}.get(x, x))
    ax.set_ylabel(y)
    ax.set_title(f"Quality vs cost  (marker area ~ {size})")
    savefig(fig, path, show)


def mcnemar_matrix(runs: dict):
    names = list(runs)
    correct = {n: runs[n]["preds"]["correct"].values.astype(bool) for n in names}
    P = pd.DataFrame(np.nan, index=names, columns=names)
    pairs, ps = [], []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res = mcnemar_test(correct[a], correct[b])
            pairs.append((a, b))
            ps.append(res["p_value"])
    adj = holm_correct(ps) if ps else []
    for (a, b), p in zip(pairs, adj):
        P.loc[a, b] = P.loc[b, a] = p
    return P, pd.DataFrame([dict(model_a=a, model_b=b, p_raw=p, p_holm=q) for (a, b), p, q in zip(pairs, ps, adj)])


def plot_pvalue_matrix(P, path=None, show=True):
    fig, ax = plt.subplots(figsize=(1.1 * len(P) + 3, 1.0 * len(P) + 1.5))
    M = P.values.astype(float)
    _heat(ax, M, list(P.columns), list(P.index), lambda v: f"{v:.3f}", vmin=0, vmax=1, cmap=SEQ_CMAP.reversed(), light_high=True,
          title="Pairwise McNemar test (Holm-adjusted p)  - dark = significant difference")
    savefig(fig, path, show)


# ------------------------------------------------------------------------------------------------
# Kaggle / single-notebook helpers
# ------------------------------------------------------------------------------------------------
def find_data_dir(hint: str = "Dataset", roots=("/kaggle/input", "/content", ".")) -> str:
    """Locate the folder that holds train/ val/ test/. Order: $EXP_DATA_DIR, then a search under `roots`
    (Kaggle mounts uploaded datasets below /kaggle/input/<dataset-name>/...)."""
    if os.environ.get("EXP_DATA_DIR"):
        return os.environ["EXP_DATA_DIR"]

    def ok(p: Path) -> bool:
        return all((p / s).is_dir() for s in ("train", "val", "test"))

    cands = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        if ok(root):
            cands.append(root)
        base_depth = len(root.parts)
        for dp, dn, _ in os.walk(root, followlinks=True):
            p = Path(dp)
            if len(p.parts) - base_depth >= 5:
                dn[:] = []
                continue
            if ok(p):
                cands.append(p)
                dn[:] = []                       # do not descend into the dataset itself
        if cands:
            break
    if not cands:
        raise FileNotFoundError(
            "Could not find a folder containing train/ val/ test/. On Kaggle: add your dataset via '+ Add Input'. "
            "Elsewhere: set DATA_DIR by hand or EXP_DATA_DIR.")
    cands.sort(key=lambda p: (p.name != hint, len(p.parts)))
    print("dataset found at:", cands[0], "" if len(cands) == 1 else f"(other candidates: {[str(c) for c in cands[1:4]]})")
    return str(cands[0])


def default_results_dir() -> str:
    """/kaggle/working/results on Kaggle (only /kaggle/working is kept as notebook output), else ./results."""
    if os.environ.get("EXP_RESULTS_DIR"):
        return os.environ["EXP_RESULTS_DIR"]
    return "/kaggle/working/results" if Path("/kaggle/working").is_dir() else "results"


def setup_runtime(min_keras: int = 3) -> dict:
    """Print versions + devices, enable GPU memory growth, check Keras >= 3."""
    import tensorflow as tf
    import keras
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    info = dict(python=platform.python_version(), tensorflow=tf.__version__, keras=keras.__version__,
                gpus=[g.name for g in gpus], on_kaggle=Path("/kaggle").is_dir())
    print(info)
    if int(keras.__version__.split(".")[0]) < min_keras:
        raise RuntimeError(f"Keras >= {min_keras} required (found {keras.__version__}); run: pip install -U 'tensorflow>=2.16'")
    if not gpus:
        print("WARNING: no GPU detected. Training will be slow - on Kaggle set Accelerator = GPU (Settings panel).")
    return info


def collect_runs(dest: str, roots=None, verbose: bool = True) -> str:
    """Gather finished runs (folders holding tables/test_summary.json) from several places into one folder, so a comparison
    notebook can read runs that were produced by different notebooks. On Kaggle, add each training notebook as an input
    ('+ Add Input' -> Notebook Output); its files appear under /kaggle/input/<notebook>/. Model weights and figures are skipped."""
    import shutil
    roots = list(roots) if roots else ["/kaggle/working/results", "/kaggle/input", "results"]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    found = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir() or root.resolve() == dest.resolve():
            continue
        base_depth = len(root.parts)
        for dp, dn, _ in os.walk(root, followlinks=True):
            p = Path(dp)
            if len(p.parts) - base_depth > 6:
                dn[:] = []
                continue
            dn[:] = [d for d in dn if d not in {"train", "val", "test", "figures", "arrays"}]
            if (p / "tables" / "test_summary.json").exists():
                found.setdefault(p.name, p)
                dn[:] = []
    for name, src in found.items():
        out = dest / name
        if out.exists():
            shutil.rmtree(out)
        (out / "tables").mkdir(parents=True)
        for f in (src / "tables").iterdir():
            if f.is_file():
                shutil.copy2(f, out / "tables" / f.name)
        for fn in ("history.csv", "efficiency.json", "config.json", "training_summary.json", "summary.json"):
            if (src / fn).exists():
                shutil.copy2(src / fn, out / fn)
        for fn in ("val_probs.npy", "test_probs.npy"):
            if (src / "arrays" / fn).exists():
                (out / "arrays").mkdir(exist_ok=True)
                shutil.copy2(src / "arrays" / fn, out / "arrays" / fn)
        if verbose:
            print(f"  collected {name:30s} <- {src}")
    if not found:
        raise FileNotFoundError(f"No finished runs found under {roots}. Run the model notebooks first (and add their output as input).")
    return str(dest)
