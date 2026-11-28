"""Entraînement de YOLOv8n sur HaGRID : boucle PyTorch simple.

Usage : python train.py [--epochs 30] [--batch 64] [--lr 1e-3]
"""
import argparse

import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_convert, box_iou

from config import CLASSES, IMG_SIZE, WEIGHTS
from dataset import HagridDataset, collate
from model import build_model, postprocess, predict_raw


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        # La loss YOLOv8 renvoie (box, cls, dfl) multipliés par la taille du batch.
        loss, _ = model.loss(batch)
        loss = loss.sum()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        total += loss.item() / len(batch["img"])
    return total / len(loader)


@torch.no_grad()
def evaluate(model, loader, device, iou_threshold=0.5):
    """Précision / rappel : une détection est juste si IoU >= 0.5 ET bonne classe."""
    model.eval()
    tp = fp = fn = 0
    for batch in loader:
        detections = postprocess(predict_raw(model, batch["img"].to(device)))
        for i, (pred_boxes, _, pred_classes) in enumerate(detections):
            mine = batch["batch_idx"] == i
            true_boxes = box_convert(batch["bboxes"][mine] * IMG_SIZE, "cxcywh", "xyxy")
            true_classes = batch["cls"][mine, 0].long()

            matched = set()
            # Les détections sortent triées par score : on les associe une par une
            # à la vraie main la plus proche, chaque vraie main au plus une fois.
            for box, cls in zip(pred_boxes.cpu(), pred_classes.cpu()):
                if len(true_boxes) > 0:
                    ious = box_iou(box[None], true_boxes)[0]
                    best = ious.argmax().item()
                    if (ious[best] >= iou_threshold and best not in matched
                            and cls == true_classes[best]):
                        tp += 1
                        matched.add(best)
                        continue
                fp += 1
            fn += len(true_boxes) - len(matched)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return precision, recall, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader = DataLoader(HagridDataset("train", train=True), batch_size=args.batch,
                              shuffle=True, num_workers=args.workers, collate_fn=collate)
    val_loader = DataLoader(HagridDataset("val"), batch_size=args.batch,
                            num_workers=args.workers, collate_fn=collate)
    print(f"Classes : {CLASSES}")
    print(f"train {len(train_loader.dataset)} images, val {len(val_loader.dataset)} images")

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        precision, recall, f1 = evaluate(model, val_loader, device)
        print(f"epoch {epoch:3d}/{args.epochs}  loss {loss:.3f} | "
              f"val P {precision:.3f} R {recall:.3f} F1 {f1:.3f}")

        if f1 > best_f1:  # on garde le meilleur modèle sur la validation
            best_f1 = f1
            WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), WEIGHTS)

    print(f"Meilleur F1 val : {best_f1:.3f}  -> {WEIGHTS}")


if __name__ == "__main__":
    main()
