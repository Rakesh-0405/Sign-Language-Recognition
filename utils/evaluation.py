"""
Evaluation helpers: confusion matrix, precision / recall / F1, overall accuracy
and plots. Only NumPy and Matplotlib are needed for the maths.
All numbers are COMPUTED from your own test images - nothing here is hard-coded.
"""
import json
from pathlib import Path

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes):
    """Rows = true class, columns = predicted class."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        matrix[int(t), int(p)] += 1
    return matrix


def compute_metrics(matrix, labels):
    """Return dict with overall accuracy and per-class precision/recall/F1/support."""
    total = int(matrix.sum())
    correct = int(np.trace(matrix))
    accuracy = correct / total if total else 0.0

    per_class = []
    for i, label in enumerate(labels):
        tp = int(matrix[i, i])
        fp = int(matrix[:, i].sum() - tp)
        fn = int(matrix[i, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append({"label": label, "precision": precision, "recall": recall,
                          "f1": f1, "support": int(matrix[i, :].sum())})

    present = [c for c in per_class if c["support"] > 0]
    macro_f1 = float(np.mean([c["f1"] for c in present])) if present else 0.0
    return {"accuracy": accuracy, "correct": correct, "total": total,
            "macro_f1": macro_f1, "per_class": per_class}


def format_report(metrics):
    lines = [f"{'class':>8} {'precision':>10} {'recall':>8} {'f1-score':>9} {'images':>7}",
             "-" * 46]
    for c in metrics["per_class"]:
        lines.append(f"{c['label']:>8} {c['precision']:>10.3f} {c['recall']:>8.3f} "
                     f"{c['f1']:>9.3f} {c['support']:>7d}")
    lines.append("-" * 46)
    lines.append(f"Overall accuracy : {metrics['accuracy'] * 100:.2f}%  "
                 f"({metrics['correct']} correct out of {metrics['total']} test images)")
    lines.append(f"Macro F1-score   : {metrics['macro_f1']:.3f}")
    return "\n".join(lines)


def save_confusion_matrix_png(matrix, labels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(labels)
    size = max(6, min(14, 0.5 * n + 3))
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted sign")
    ax.set_ylabel("True sign")
    ax.set_title("Confusion matrix (test set)")
    if n <= 30:
        threshold = matrix.max() / 2 if matrix.max() else 0
        for i in range(n):
            for j in range(n):
                if matrix[i, j]:
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=6,
                            color="white" if matrix[i, j] > threshold else "black")
    fig.colorbar(image, fraction=0.046, pad=0.04)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=150)
    plt.close(fig)


def save_training_curves_png(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["loss"]) + 1)
    ax1.plot(epochs, history["accuracy"], label="training")
    ax1.plot(epochs, history["val_accuracy"], label="validation")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax2.plot(epochs, history["loss"], label="training")
    ax2.plot(epochs, history["val_loss"], label="validation")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=150)
    plt.close(fig)


def predict_dataset(model, dataset):
    """Run the model over a (non-shuffled) tf.data dataset -> (y_true, y_pred) lists."""
    y_true, y_pred = [], []
    for images, labels in dataset:
        probabilities = np.asarray(model(images, training=False))
        y_pred.extend(np.argmax(probabilities, axis=1).tolist())
        y_true.extend(np.asarray(labels).tolist())
    return y_true, y_pred


def evaluate_and_save(model, test_ds, class_names, output_dir):
    """Evaluate on the test set, print and save report + confusion matrix + metrics.json."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_pred = predict_dataset(model, test_ds)
    matrix = confusion_matrix(y_true, y_pred, len(class_names))
    metrics = compute_metrics(matrix, class_names)
    report = format_report(metrics)

    (output_dir / "classification_report.txt").write_text(report + "\n", encoding="utf-8")
    save_confusion_matrix_png(matrix, class_names, output_dir / "confusion_matrix.png")
    (output_dir / "metrics.json").write_text(
        json.dumps({k: v for k, v in metrics.items()}, indent=2), encoding="utf-8")
    return metrics, report
