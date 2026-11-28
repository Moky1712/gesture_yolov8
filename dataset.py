"""Dataset PyTorch : image 256x256 + liste des mains au format attendu par YOLOv8.

Chaque élément renvoie :
    image  : tenseur (3, 256, 256), pixels entre 0 et 1
    labels : tenseur (N, 5), une ligne par main = [classe, cx, cy, w, h]
             avec cx, cy, w, h normalisés (0-1) dans l'image 256x256

Le nombre de mains varie d'une image à l'autre : collate() les met
bout à bout et note dans "batch_idx" à quelle image appartient chaque main.
"""
import json
import random

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from config import DATA_DIR, IMG_SIZE


def letterbox(image):
    """Redimensionne en gardant les proportions, puis complète en gris en bas/à droite.

    Retourne l'image 256x256 et le facteur d'échelle appliqué.
    """
    w, h = image.size
    scale = IMG_SIZE / max(w, h)
    resized = image.resize((round(w * scale), round(h * scale)))
    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (114, 114, 114))
    canvas.paste(resized, (0, 0))
    return canvas, scale


class HagridDataset(Dataset):
    def __init__(self, split, train=False):
        self.image_dir = DATA_DIR / split / "images"
        self.records = json.loads((DATA_DIR / split / "labels.json").read_text())
        self.train = train
        self.color_jitter = transforms.ColorJitter(brightness=0.4, contrast=0.4,
                                                   saturation=0.3, hue=0.02)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        record = self.records[i]
        image = Image.open(self.image_dir / record["file"]).convert("RGB")
        boxes = torch.tensor(record["boxes"])  # (N, 4) x1, y1, x2, y2 normalisés

        if self.train:
            image = self.color_jitter(image)
            if random.random() < 0.5:  # miroir horizontal
                image = TF.hflip(image)
                boxes = torch.stack([1 - boxes[:, 2], boxes[:, 1],
                                     1 - boxes[:, 0], boxes[:, 3]], dim=1)

        # Boîtes normalisées -> pixels de l'image d'origine -> pixels après letterbox
        w, h = image.size
        image, scale = letterbox(image)
        boxes = boxes * torch.tensor([w, h, w, h]) * scale

        # (x1, y1, x2, y2) en pixels -> (cx, cy, w, h) normalisés par 256
        cxcywh = torch.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2,
                              boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], dim=1)
        classes = torch.tensor(record["labels"], dtype=torch.float32)[:, None]
        labels = torch.cat([classes, cxcywh / IMG_SIZE], dim=1)

        return TF.to_tensor(image), labels


def collate(samples):
    """Assemble un batch dans le format de YOLOv8 (dict img / batch_idx / cls / bboxes)."""
    images = torch.stack([image for image, _ in samples])
    labels = torch.cat([labels for _, labels in samples])
    batch_idx = torch.cat([torch.full((len(labels),), float(i))
                           for i, (_, labels) in enumerate(samples)])
    return {"img": images, "batch_idx": batch_idx,
            "cls": labels[:, :1], "bboxes": labels[:, 1:]}
