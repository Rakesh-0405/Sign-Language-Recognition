"""
Train the letter classifier used by the browser app (web_app.py). Needs only NumPy.

    python train_landmarks.py

Input : data/landmarks/asl_landmarks.npz   21 hand points per example (see README)
Output: models/landmark_model.json         weights, run directly in the browser
        outputs/landmark_*.txt / .png      measured accuracy

Each hand is described by the 21 points MediaPipe finds. They are centred and
scaled, so the position in the picture and the distance to the camera do not matter.
Rotation is kept, because it distinguishes letters such as U/H and K/P.
"""
import json

import numpy as np

import config
from utils.evaluation import (compute_metrics, confusion_matrix, format_report,
                              save_confusion_matrix_png)

DATA_PATH = config.DATA_DIR / "landmarks" / "asl_landmarks.npz"
MODEL_PATH = config.MODEL_DIR / "landmark_model.json"
HIDDEN = (192, 96)
EPOCHS = 60
BATCH = 128
BLOCKS = 10         # each letter is cut into this many consecutive runs; 2 are held out


def features(points):
    """(N, 21, 3) points -> (N, 63) inputs. Must match features() in templates/index.html."""
    p = points - points[:, :1]                                   # wrist at the origin
    scale = np.sqrt((p[:, :, :2] ** 2).sum(2)).max(1)            # farthest point = 1
    return (p / np.maximum(scale, 1e-6)[:, None, None]).reshape(len(p), -1)


def augment(points, rng):
    """Random mirror (left/right hand), tilt, stretch and jitter."""
    n = len(points)
    p = points - points[:, :1]
    p = p / np.sqrt((p[:, :, :2] ** 2).sum(2)).max(1)[:, None, None]
    p[:, :, 0] *= np.where(rng.random(n) < 0.5, -1, 1)[:, None]
    p[:, :, 0] *= rng.uniform(0.8, 1.25, (n, 1))
    p[:, :, 2] *= rng.uniform(0.7, 1.3, (n, 1))
    a = rng.normal(0, np.radians(9), (n, 1))
    x, y = p[:, :, 0].copy(), p[:, :, 1].copy()
    p[:, :, 0], p[:, :, 1] = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    return p + rng.normal(0, 0.012, p.shape)


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def predict(params, x):
    for w, b in params[:-1]:
        x = np.maximum(x @ w + b, 0)
    w, b = params[-1]
    return softmax(x @ w + b)


def train(points, y, seed=config.SEED):
    """A small fully-connected network trained with Adam, balanced over the letters."""
    rng = np.random.default_rng(seed)
    sizes = (63,) + HIDDEN + (len(config.CLASSES),)
    params = [[(rng.normal(0, np.sqrt(2 / a), (a, b))).astype(np.float32),
               np.zeros(b, np.float32)] for a, b in zip(sizes, sizes[1:])]
    m = [[np.zeros_like(v) for v in layer] for layer in params]
    s = [[np.zeros_like(v) for v in layer] for layer in params]
    prob = 1 / np.bincount(y, minlength=len(config.CLASSES))[y]
    prob /= prob.sum()
    steps = max(len(y) // BATCH, 1)
    step = 0
    for epoch in range(EPOCHS):
        lr = 0.002 * 0.5 * (1 + np.cos(np.pi * epoch / EPOCHS)) + 1e-5
        order = rng.choice(len(y), steps * BATCH, p=prob)
        xs = features(augment(points[order], rng)).astype(np.float32)
        for k in range(steps):
            x, t = xs[k * BATCH:(k + 1) * BATCH], y[order[k * BATCH:(k + 1) * BATCH]]
            acts, masks = [x], []
            for w, b in params[:-1]:
                h = np.maximum(acts[-1] @ w + b, 0)
                mask = (rng.random(h.shape) < 0.8).astype(np.float32) / 0.8
                acts.append(h * mask)
                masks.append((h > 0) * mask)
            grad = softmax(acts[-1] @ params[-1][0] + params[-1][1])
            grad = (grad - 0.95 * np.eye(grad.shape[1], dtype=np.float32)[t]
                    - 0.05 / grad.shape[1]) / len(x)             # label smoothing 0.05
            step += 1
            for i in range(len(params) - 1, -1, -1):
                grads = (acts[i].T @ grad + 1e-4 * params[i][0], grad.sum(0))
                if i:
                    grad = (grad @ params[i][0].T) * masks[i - 1]
                for j, g in enumerate(grads):
                    m[i][j] = 0.9 * m[i][j] + 0.1 * g
                    s[i][j] = 0.999 * s[i][j] + 0.001 * g * g
                    params[i][j] -= (lr * (m[i][j] / (1 - 0.9 ** step))
                                     / (np.sqrt(s[i][j] / (1 - 0.999 ** step)) + 1e-8)).astype(np.float32)
    return params


def held_out_mask(y, source):
    """Hold out consecutive runs, not random images: neighbouring frames are near-copies."""
    mask = np.zeros(len(y), bool)
    for src in np.unique(source):
        for c in np.unique(y):
            idx = np.flatnonzero((y == c) & (source == src))
            block = np.arange(len(idx)) * BLOCKS // max(len(idx), 1)
            mask[idx[(block == 3) | (block == 7)]] = True
    return mask


def main():
    if not DATA_PATH.exists():
        print(f"ERROR: {DATA_PATH} not found.")
        return 1
    data = np.load(DATA_PATH, allow_pickle=False)
    points, y, source = data["points"].astype(np.float64), data["labels"].astype(int), data["source"]
    labels = config.CLASSES
    print(f"{len(y)} examples, {len(np.unique(y))} letters")

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    test = held_out_mask(y, source)
    params = train(points[~test], y[~test])
    pred = predict(params, features(points[test])).argmax(1)
    matrix = confusion_matrix(y[test], pred, len(labels))
    report = "Held-out part of the data:\n" + format_report(compute_metrics(matrix, labels))
    save_confusion_matrix_png(matrix, labels, config.OUTPUT_DIR / "landmark_confusion_matrix.png")
    for src in np.unique(source):       # strictest test: people/cameras never seen in training
        rest = source != src
        if rest.any():
            p = predict(train(points[rest], y[rest]), features(points[~rest])).argmax(1)
            report += (f"\nTrained without source {src}, tested on it: "
                       f"{(p == y[~rest]).mean() * 100:.2f}% of {len(p)} examples")
    print(report)
    (config.OUTPUT_DIR / "landmark_report.txt").write_text(report + "\n", encoding="utf-8")

    params = train(points, y)           # the shipped model learns from everything
    config.MODEL_DIR.mkdir(exist_ok=True)
    MODEL_PATH.write_text(json.dumps({"labels": labels, "layers": [
        {"w": np.round(w, 4).tolist(), "b": np.round(b, 4).tolist()} for w, b in params]}),
        encoding="utf-8")
    print("Saved", MODEL_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
