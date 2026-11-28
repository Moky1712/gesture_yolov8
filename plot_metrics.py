"""Courbes de métriques du modèle entraîné sur un split (test par défaut).

Usage : python plot_metrics.py [--split test] [--batch 64]

Produit dans runs/plots/ :
    pr_curve.png         courbe précision / rappel par classe + AP@0.5 (et mAP)
    vs_confidence.png    précision, rappel et F1 en fonction du seuil de confiance
    confusion_matrix.png matrice de confusion au seuil CONF_THRESHOLD
    per_class.png        précision / rappel / F1 par classe au seuil CONF_THRESHOLD

Une détection est juste si IoU >= 0.5 avec une vraie main de la même classe
(chaque vraie main est associée au plus une fois, détections triées par score).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_convert, box_iou

from config import CLASSES, CONF_THRESHOLD, IMG_SIZE, WEIGHTS
from dataset import HagridDataset, collate
from model import build_model, postprocess, predict_raw

IOU_THRESHOLD = 0.5
LOW_CONF = 0.001   # on garde presque toutes les détections pour tracer les courbes
OUT_DIR = WEIGHTS.parent / "plots"


@torch.no_grad()
def collect(model, loader, device):
    """Parcourt le split et renvoie, pour chaque image, (détections, vérités)."""
    model.eval()
    images = []
    for batch in loader:
        detections = postprocess(predict_raw(model, batch["img"].to(device)),
                                 conf_threshold=LOW_CONF)
        for i, (boxes, scores, classes) in enumerate(detections):
            mine = batch["batch_idx"] == i
            true_boxes = box_convert(batch["bboxes"][mine] * IMG_SIZE, "cxcywh", "xyxy")
            true_classes = batch["cls"][mine, 0].long()
            images.append(((boxes.cpu(), scores.cpu(), classes.cpu()),
                           (true_boxes, true_classes)))
    return images


def match_same_class(images):
    """Pour chaque détection : (score, classe, vrai positif ?) + nombre de vraies mains par classe."""
    scores, classes, is_tp = [], [], []
    n_true = np.zeros(len(CLASSES), dtype=int)
    for (boxes, s, c), (true_boxes, true_classes) in images:
        n_true += np.bincount(true_classes.numpy(), minlength=len(CLASSES))
        ious = box_iou(boxes, true_boxes) if len(true_boxes) else torch.zeros(len(boxes), 0)
        matched = set()
        for k in s.argsort(descending=True).tolist():
            hit = False
            candidates = [j for j in range(len(true_boxes))
                          if true_classes[j] == c[k] and j not in matched]
            if candidates:
                best = max(candidates, key=lambda j: ious[k, j])
                if ious[k, best] >= IOU_THRESHOLD:
                    matched.add(best)
                    hit = True
            scores.append(s[k].item())
            classes.append(c[k].item())
            is_tp.append(hit)
    return np.array(scores), np.array(classes), np.array(is_tp), n_true


def pr_curve(scores, is_tp, n_true):
    """Précision et rappel cumulés quand on descend le seuil de confiance."""
    order = np.argsort(-scores)
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    recall = tp / max(n_true, 1)
    precision = tp / np.maximum(tp + fp, 1)
    return precision, recall, scores[order]


def average_precision(precision, recall):
    """AP façon COCO/VOC : aire sous l'enveloppe décroissante de la courbe P/R."""
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def plot_pr(scores, classes, is_tp, n_true):
    fig, ax = plt.subplots(figsize=(7, 6))
    aps = []
    for c, name in enumerate(CLASSES):
        mine = classes == c
        precision, recall, _ = pr_curve(scores[mine], is_tp[mine], n_true[c])
        ap = average_precision(precision, recall)
        aps.append(ap)
        ax.plot(recall, precision, label=f"{name}  AP={ap:.3f}")
    precision, recall, _ = pr_curve(scores, is_tp, n_true.sum())
    ax.plot(recall, precision, "k--", lw=2, label=f"toutes classes  mAP={np.mean(aps):.3f}")
    ax.set(xlabel="Rappel", ylabel="Précision", xlim=(0, 1), ylim=(0, 1.02),
           title=f"Courbe précision / rappel (IoU ≥ {IOU_THRESHOLD})")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pr_curve.png", dpi=150)
    return aps


def plot_vs_confidence(scores, is_tp, n_true):
    thresholds = np.linspace(0.0, 1.0, 201)
    precision, recall, f1 = [], [], []
    for t in thresholds:
        keep = scores >= t
        tp = is_tp[keep].sum()
        p = tp / max(keep.sum(), 1)
        r = tp / max(n_true.sum(), 1)
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / max(p + r, 1e-9))
    best = int(np.argmax(f1))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, precision, label="Précision")
    ax.plot(thresholds, recall, label="Rappel")
    ax.plot(thresholds, f1, label="F1", lw=2)
    ax.axvline(CONF_THRESHOLD, color="gray", ls="--",
               label=f"CONF_THRESHOLD = {CONF_THRESHOLD}")
    ax.plot(thresholds[best], f1[best], "ko")
    ax.annotate(f"F1 max {f1[best]:.3f}\nà {thresholds[best]:.2f}",
                (thresholds[best], f1[best]), xytext=(10, -35), textcoords="offset points")
    ax.set(xlabel="Seuil de confiance", ylabel="Score", xlim=(0, 1), ylim=(0, 1.02),
           title="Précision / rappel / F1 selon le seuil de confiance")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "vs_confidence.png", dpi=150)
    return thresholds[best], f1[best]


def confusion(images):
    """Matrice (vraie classe, classe prédite) au seuil CONF_THRESHOLD.

    Association par IoU sans regarder la classe ; la dernière ligne/colonne
    "fond" compte les fausses détections (ligne) et les mains ratées (colonne).
    """
    n = len(CLASSES)
    matrix = np.zeros((n + 1, n + 1), dtype=int)
    for (boxes, s, c), (true_boxes, true_classes) in images:
        keep = s >= CONF_THRESHOLD
        boxes, s, c = boxes[keep], s[keep], c[keep]
        ious = box_iou(boxes, true_boxes) if len(true_boxes) else torch.zeros(len(boxes), 0)
        matched = set()
        for k in s.argsort(descending=True).tolist():
            candidates = [j for j in range(len(true_boxes)) if j not in matched]
            best = max(candidates, key=lambda j: ious[k, j]) if candidates else None
            if best is not None and ious[k, best] >= IOU_THRESHOLD:
                matched.add(best)
                matrix[true_classes[best], c[k]] += 1
            else:
                matrix[n, c[k]] += 1
        for j in range(len(true_boxes)):
            if j not in matched:
                matrix[true_classes[j], n] += 1
    return matrix


def plot_confusion(matrix):
    labels = CLASSES + ["fond"]
    # Normalisée par ligne (part de chaque vraie classe), sauf la ligne "fond".
    norm = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j]:
                ax.text(j, i, f"{matrix[i, j]}", ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Prédit", ylabel="Vrai",
           title=f"Matrice de confusion (conf ≥ {CONF_THRESHOLD}, IoU ≥ {IOU_THRESHOLD})")
    fig.colorbar(im, ax=ax, label="part de la ligne")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)


def plot_per_class(matrix):
    n = len(CLASSES)
    tp = np.diag(matrix)[:n]
    precision = tp / np.maximum(matrix[:, :n].sum(axis=0), 1)
    recall = tp / np.maximum(matrix[:n, :].sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)

    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(8, 5))
    for offset, values, name in [(-0.27, precision, "Précision"), (0, recall, "Rappel"),
                                 (0.27, f1, "F1")]:
        bars = ax.bar(x + offset, values, width=0.27, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, CLASSES)
    ax.set(ylim=(0, 1.1), ylabel="Score",
           title=f"Métriques par classe (conf ≥ {CONF_THRESHOLD}, IoU ≥ {IOU_THRESHOLD})")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "per_class.png", dpi=150)
    return precision, recall, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.to(device)
    loader = DataLoader(HagridDataset(args.split), batch_size=args.batch,
                        num_workers=args.workers, collate_fn=collate)

    print(f"Évaluation de {WEIGHTS} sur {args.split} ({len(loader.dataset)} images)...")
    images = collect(model, loader, device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    scores, classes, is_tp, n_true = match_same_class(images)
    aps = plot_pr(scores, classes, is_tp, n_true)
    best_t, best_f1 = plot_vs_confidence(scores, is_tp, n_true)
    matrix = confusion(images)
    plot_confusion(matrix)
    precision, recall, f1 = plot_per_class(matrix)

    print(f"\n{'classe':<12}{'AP@0.5':>8}{'P':>8}{'R':>8}{'F1':>8}")
    for name, ap, p, r, f in zip(CLASSES, aps, precision, recall, f1):
        print(f"{name:<12}{ap:>8.3f}{p:>8.3f}{r:>8.3f}{f:>8.3f}")
    print(f"\nmAP@0.5 : {np.mean(aps):.3f}")
    print(f"F1 max {best_f1:.3f} au seuil {best_t:.2f} (CONF_THRESHOLD actuel : {CONF_THRESHOLD})")
    print(f"Figures -> {OUT_DIR}")


if __name__ == "__main__":
    main()
