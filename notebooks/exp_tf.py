"""
exp_tf.py - TensorFlow / Keras side of the embroidery experiments.

    - tf.data pipeline (decode -> resize -> uint8 cache -> float32)
    - model-specific ImageNet preprocessing *inside* the model (Preprocess layer)
    - transfer-learning model + from-scratch custom CNN (same layer naming, so Grad-CAM,
      embeddings and efficiency code work for every model)
    - multi-phase training with global best-checkpoint selection
    - Grad-CAM, embeddings, efficiency profiling

Model inputs are float32 images in the 0-255 range, shape (H, W, 3).
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers

import exp_utils as U

AUTOTUNE = tf.data.AUTOTUNE

# Which preprocessing each ImageNet backbone expects (what keras.applications.<m>.preprocess_input does).
BACKBONES = {
    "ResNet50":       dict(fn=keras.applications.ResNet50,       mode="caffe"),   # BGR, mean-subtracted
    "InceptionV3":    dict(fn=keras.applications.InceptionV3,    mode="tf"),      # [-1, 1]
    "MobileNetV2":    dict(fn=keras.applications.MobileNetV2,    mode="tf"),      # [-1, 1]
    "DenseNet121":    dict(fn=keras.applications.DenseNet121,    mode="torch"),   # /255, mean/std
    "EfficientNetB0": dict(fn=keras.applications.EfficientNetB0, mode="none"),    # has rescaling built in (expects 0-255)
}


def set_seed(seed=42):
    import random
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def make_dataset(df, img_size, batch_size, training, n_classes, seed=42, cache="memory"):
    """df needs columns path + label. Training=True shuffles every epoch. Labels are one-hot."""
    paths = df.path.astype(str).values
    labels = df.label.astype("int32").values
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load(p, l):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, [img_size, img_size], method="bilinear", antialias=True)
        return tf.cast(tf.round(tf.clip_by_value(img, 0.0, 255.0)), tf.uint8), l

    ds = ds.map(load, num_parallel_calls=AUTOTUNE)
    if cache == "memory":
        ds = ds.cache()
    elif cache not in (None, "none", ""):
        ds = ds.cache(str(cache))
    if training:
        ds = ds.shuffle(min(len(df), 4096), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, l: (tf.cast(x, tf.float32), tf.one_hot(l, n_classes)), num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def load_images(paths, img_size) -> np.ndarray:
    """Load images exactly like the training pipeline (uint8 array, N x H x W x 3)."""
    out = []
    for p in paths:
        img = tf.io.decode_image(tf.io.read_file(str(p)), channels=3, expand_animations=False)
        img = tf.image.resize(img, [img_size, img_size], method="bilinear", antialias=True)
        out.append(tf.cast(tf.round(tf.clip_by_value(img, 0, 255)), tf.uint8).numpy())
    return np.stack(out)


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------

@keras.saving.register_keras_serializable(package="exp")
class Preprocess(layers.Layer):
    """Backbone-specific input scaling, applied inside the model so saved models accept raw 0-255 images."""

    def __init__(self, mode="none", **kw):
        super().__init__(**kw)
        self.mode = mode

    def call(self, x):
        if self.mode == "tf":
            return x / 127.5 - 1.0
        if self.mode == "torch":
            mean = keras.ops.convert_to_tensor([0.485, 0.456, 0.406], dtype=x.dtype)
            std = keras.ops.convert_to_tensor([0.229, 0.224, 0.225], dtype=x.dtype)
            return (x / 255.0 - mean) / std
        if self.mode == "caffe":
            mean = keras.ops.convert_to_tensor([103.939, 116.779, 123.68], dtype=x.dtype)
            return keras.ops.flip(x, axis=-1) - mean          # RGB -> BGR, subtract ImageNet BGR mean
        if self.mode == "scale01":
            return x / 255.0
        return x

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        return {**super().get_config(), "mode": self.mode}


def _augment_block():
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.08),
        layers.RandomZoom(0.1), layers.RandomContrast(0.15)], name="augment")


def _head(x, n_classes, head_units, dropout):
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(head_units, activation="relu", name="head_dense")(x)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    return layers.Dense(n_classes, activation="softmax", name="probs")(x)


def build_transfer_model(name, img_size, n_classes, head_units=128, dropout=0.3, online_aug=False, weights=None):
    """ImageNet backbone (frozen) + GAP -> Dense -> Dropout -> softmax. Layer names: preprocess, backbone, gap, ..."""
    if name not in BACKBONES:
        raise ValueError(f"Unknown backbone {name}; choose from {list(BACKBONES)}")
    if weights is None:
        weights = os.environ.get("EXP_WEIGHTS", "imagenet")
    weights = None if str(weights).lower() == "none" else weights
    spec = BACKBONES[name]
    shape = (img_size, img_size, 3)
    inp = keras.Input(shape=shape, name="image")
    x = _augment_block()(inp) if online_aug else inp
    x = Preprocess(spec["mode"], name="preprocess")(x)
    try:
        # NOTE: do not pass name= here - EfficientNet builds its weights URL from the model name
        # (name="backbone" -> .../backbone_notop.h5 -> 403). Re-wrap under the name we need afterwards.
        inner = spec["fn"](include_top=False, weights=weights, input_shape=shape)
        base = keras.Model(inner.input, inner.output, name="backbone")
    except Exception as e:      # most common cause on Kaggle: Internet switched off -> ImageNet weights cannot be downloaded
        raise RuntimeError(
            f"Could not load '{weights}' weights for {name}: {e}\n"
            "On Kaggle turn Internet ON (Settings panel, needs a phone-verified account) or attach the Keras "
            "weights file and pass its path via weights=<file>.") from e
    base.trainable = False
    x = base(x, training=False)           # BatchNorm stays in inference mode during fine-tuning
    out = _head(x, n_classes, head_units, dropout)
    return keras.Model(inp, out, name=f"{name}_clf")


def build_custom_cnn(img_size, n_classes, base_filters=32, blocks=5, max_filters=256, dropout=0.4,
                     head_units=128, l2=1e-4, spatial_dropout=0.1, online_aug=False):
    """VGG-style CNN trained from scratch: [Conv-BN-ReLU x2 -> MaxPool -> SpatialDropout] x blocks -> GAP -> head."""
    shape = (img_size, img_size, 3)
    reg = keras.regularizers.l2(l2) if l2 else None
    bb_in = keras.Input(shape=shape, name="bb_in")
    h = bb_in
    for b in range(blocks):
        f = min(base_filters * 2 ** b, max_filters)
        for j in range(2):
            h = layers.Conv2D(f, 3, padding="same", use_bias=False, kernel_regularizer=reg, name=f"conv{b + 1}_{j + 1}")(h)
            h = layers.BatchNormalization(name=f"bn{b + 1}_{j + 1}")(h)
            h = layers.Activation("relu", name=f"relu{b + 1}_{j + 1}")(h)
        h = layers.MaxPooling2D(2, name=f"pool{b + 1}")(h)
        h = layers.SpatialDropout2D(spatial_dropout, name=f"sdrop{b + 1}")(h)
    backbone = keras.Model(bb_in, h, name="backbone")
    inp = keras.Input(shape=shape, name="image")
    x = _augment_block()(inp) if online_aug else inp
    x = Preprocess("scale01", name="preprocess")(x)
    x = backbone(x)
    out = _head(x, n_classes, head_units, dropout)
    return keras.Model(inp, out, name="EmbroideryCNN")


def param_counts(model) -> dict:
    total = model.count_params()
    train = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    return dict(total=int(total), trainable=train, non_trainable=int(total - train))


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def compile_model(model, lr, label_smoothing=0.0):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=[keras.metrics.CategoricalAccuracy(name="acc"),
                 keras.metrics.TopKCategoricalAccuracy(k=2, name="top2"),
                 keras.metrics.AUC(name="auc"),
                 keras.metrics.F1Score(average="macro", name="f1_macro")])


def set_trainable(model, unfreeze):
    """unfreeze: "none" (head only) | int N (last N backbone layers, BatchNorm kept frozen) | "all" (everything trains)."""
    bb = model.get_layer("backbone")
    if unfreeze == "none":
        bb.trainable = False
        return
    bb.trainable = True
    if unfreeze == "all":
        return
    for l in bb.layers[:-int(unfreeze)]:
        l.trainable = False
    for l in bb.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False


class _Tracker(keras.callbacks.Callback):
    """Per-epoch time + learning rate, and best-weights bookkeeping (per phase and across phases)."""

    def __init__(self, shared, monitor="val_loss"):
        super().__init__()
        self.shared, self.monitor = shared, monitor
        self.phase_best, self.phase_weights, self.times, self.lrs = np.inf, None, [], []

    def on_epoch_begin(self, epoch, logs=None):
        self._t = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.time() - self._t)
        self.lrs.append(float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)))
        v = (logs or {}).get(self.monitor)
        if v is None or not np.isfinite(v):
            return
        if v < self.phase_best:
            self.phase_best, self.phase_weights = float(v), self.model.get_weights()
            self.phase_best_epoch = epoch + 1
        if v < self.shared["best"]:
            self.shared["best"], self.shared["weights"] = float(v), self.phase_weights
            self.shared["epoch_global"] = self.shared["offset"] + epoch + 1
            self.shared["phase"] = self.shared["phase_name"]

    def on_train_end(self, logs=None):
        if self.phase_weights is not None:      # continue the next phase from this phase's best weights
            self.model.set_weights(self.phase_weights)


def train_phases(model, train_ds, val_ds, phases, class_weight=None, label_smoothing=0.0, verbose=2):
    """Run phases sequentially. Returns (history DataFrame, summary dict). The model ends with the
    weights that achieved the lowest val_loss across ALL phases."""
    shared = dict(best=np.inf, weights=None, offset=0, epoch_global=None, phase=None, phase_name=None)
    frames, t0 = [], time.time()
    for p in phases:
        set_trainable(model, p["unfreeze"])
        compile_model(model, p["lr"], label_smoothing)
        pc = param_counts(model)
        print(f"\n=== phase '{p['name']}': lr={p['lr']:g}, unfreeze={p['unfreeze']}, trainable params={pc['trainable']:,} / {pc['total']:,}")
        shared["phase_name"] = p["name"]
        tr = _Tracker(shared)
        cbs = [tr, keras.callbacks.EarlyStopping(monitor="val_loss", patience=p["patience"], restore_best_weights=False),
               keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(1, p["patience"] // 2), min_lr=1e-7)]
        h = model.fit(train_ds, validation_data=val_ds, epochs=p["epochs"], class_weight=class_weight, callbacks=cbs, verbose=verbose, shuffle=False)
        df = pd.DataFrame(h.history)
        df["epoch_time"], df["lr"] = tr.times[:len(df)], tr.lrs[:len(df)]
        df["phase"], df["trainable_params"] = p["name"], pc["trainable"]
        frames.append(df)
        shared["offset"] += len(df)
    hist = pd.concat(frames, ignore_index=True)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    if shared["weights"] is not None:
        model.set_weights(shared["weights"])
    hist.attrs["best_epoch_global"] = shared["epoch_global"]
    summary = dict(total_train_seconds=time.time() - t0, epochs_run=len(hist), best_val_loss=shared["best"],
                   best_epoch=shared["epoch_global"], best_phase=shared["phase"],
                   phases=[dict(p) for p in phases])
    return hist, summary


def predict_probs(model, ds) -> np.ndarray:
    return model.predict(ds, verbose=0)


# --------------------------------------------------------------------------------------
# Explainability
# --------------------------------------------------------------------------------------

def gradcam(model, images, class_idx=None):
    """Grad-CAM on the backbone's last feature map, using pre-softmax logits.
    images: float array (B,H,W,3) in 0-255. Returns (cam B x h x w in [0,1], probs, class indices used)."""
    names = [l.name for l in model.layers]
    bi = names.index("backbone")
    pre, bb, head = model.get_layer("preprocess"), model.get_layer("backbone"), model.layers[bi + 1:]
    x = tf.convert_to_tensor(images, tf.float32)
    with tf.GradientTape() as tape:
        fmap = bb(pre(x), training=False)
        tape.watch(fmap)
        z = fmap
        for l in head[:-1]:
            z = l(z, training=False)
        last = head[-1]
        logits = tf.matmul(z, last.kernel) + last.bias
        ci = tf.argmax(logits, axis=1, output_type=tf.int32) if class_idx is None else tf.constant(class_idx, tf.int32)
        score = tf.gather(logits, ci, batch_dims=1)
    grads = tape.gradient(score, fmap)
    w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * fmap, axis=-1))
    cam = cam / (tf.reduce_max(cam, axis=(1, 2), keepdims=True) + 1e-8)
    return cam.numpy(), tf.nn.softmax(logits).numpy(), ci.numpy()


def plot_gradcam_grid(model, preds, class_names, img_size, n=6, seed=0, title="", path=None, show=True):
    """Rows: correct originals / their Grad-CAM / wrong originals / their Grad-CAM (columns = samples)."""
    rng = np.random.default_rng(seed)
    ok, bad = preds[preds.correct], preds[~preds.correct].sort_values("confidence", ascending=False)
    # correct: spread over classes
    pick_ok = []
    for c in class_names:
        s = ok[ok.true_class == c]
        if len(s):
            pick_ok.append(s.iloc[rng.integers(len(s))])
    pick_ok = pick_ok[:n]
    pick_bad = [r for _, r in bad.head(n).iterrows()]
    groups = [("correct", pick_ok), ("wrong", pick_bad)]
    cols = max(len(pick_ok), len(pick_bad), 1)
    fig, axes = plt.subplots(4, cols, figsize=(cols * 2.1, 4 * 2.3), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for gi, (gname, rows) in enumerate(groups):
        if not rows:
            continue
        imgs = load_images([r.path for r in rows], img_size)
        cam, _, _ = gradcam(model, imgs.astype("float32"))
        for j, (r, im, cm_) in enumerate(zip(rows, imgs, cam)):
            heat = tf.image.resize(cm_[..., None], [img_size, img_size], method="bilinear").numpy()[..., 0]
            axes[gi * 2, j].imshow(im)
            axes[gi * 2, j].set_title(f"true: {r.true_class}\npred: {r.pred_class} ({r.confidence:.2f})", fontsize=8,
                                      color=U.INK if gname == "correct" else U.PALETTE[7])
            axes[gi * 2 + 1, j].imshow(im)
            rgba = plt.cm.inferno(np.clip(heat, 0, 1))
            rgba[..., 3] = 0.10 + 0.65 * np.clip(heat, 0, 1)      # weak activations stay transparent
            axes[gi * 2 + 1, j].imshow(rgba)
        axes[gi * 2, 0].text(-0.06, 0.5, gname, transform=axes[gi * 2, 0].transAxes, rotation=90, ha="right", va="center", fontweight="bold")
    fig.suptitle(f"{title} - Grad-CAM (what the model looked at for its predicted class)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    U.savefig(fig, path, show)


def extract_embeddings(model, ds, layer="gap") -> np.ndarray:
    return keras.Model(model.input, model.get_layer(layer).output).predict(ds, verbose=0)


# --------------------------------------------------------------------------------------
# Efficiency
# --------------------------------------------------------------------------------------

def _gflops(model, img_size):
    try:
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
        fn = tf.function(lambda x: model(x, training=False))
        cf = fn.get_concrete_function(tf.TensorSpec([1, img_size, img_size, 3], tf.float32))
        frozen = convert_variables_to_constants_v2(cf)
        with frozen.graph.as_default():
            PB = tf.compat.v1.profiler.ProfileOptionBuilder
            opts = PB(PB.float_operation()).with_empty_output().build()
            info = tf.compat.v1.profiler.profile(graph=frozen.graph, run_meta=tf.compat.v1.RunMetadata(), cmd="op", options=opts)
        return float(info.total_float_ops) / 1e9
    except Exception:
        return None


def efficiency_report(model, img_size, n_latency=40, batch=32) -> dict:
    """Parameters, on-disk size, FLOPs (best effort), latency (batch 1) and throughput (batch N) on this machine."""
    pc = param_counts(model)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.keras"
        model.save(p)
        size_mb = p.stat().st_size / 1e6
    x1 = np.random.rand(1, img_size, img_size, 3).astype("float32") * 255
    xb = np.random.rand(batch, img_size, img_size, 3).astype("float32") * 255
    f = tf.function(lambda x: model(x, training=False))
    for _ in range(5):
        f(x1)
    lat = []
    for _ in range(n_latency):
        t = time.perf_counter()
        f(x1).numpy()
        lat.append((time.perf_counter() - t) * 1000)
    fb = tf.function(lambda x: model(x, training=False))
    fb(xb)
    t = time.perf_counter()
    reps = 5
    for _ in range(reps):
        fb(xb).numpy()
    thr = batch * reps / (time.perf_counter() - t)
    return dict(params_total=pc["total"], params_trainable_at_end=pc["trainable"], model_size_mb=size_mb,
                gflops=_gflops(model, img_size), latency_ms_bs1_mean=float(np.mean(lat)),
                latency_ms_bs1_p50=float(np.percentile(lat, 50)), latency_ms_bs1_p95=float(np.percentile(lat, 95)),
                throughput_img_per_s=float(thr), batch_for_throughput=batch,
                devices=[d.name for d in tf.config.list_physical_devices()])
