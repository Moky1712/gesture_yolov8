"""Le modèle : YOLOv8n pré-entraîné (COCO), tête refaite pour nos 5 classes.

On prend d'Ultralytics uniquement :
    - l'architecture YOLOv8n et ses poids pré-entraînés ;
    - sa loss (model.loss), qui implémente l'affectation des cibles (TAL),
      la perte de boîte (CIoU + DFL) et la perte de classe (BCE).
Le Dataset, le DataLoader, la boucle d'entraînement et le post-traitement
sont écrits ici, en PyTorch.

En mode eval, YOLOv8n renvoie pour une image 256x256 un tenseur (B, 4 + 5, 1344) :
pour chacune des 1344 positions (grilles 32x32 + 16x16 + 8x8),
    [0:4] la boîte (cx, cy, w, h) en pixels,
    [4:9] la probabilité de chaque classe (sigmoïde).
"""
import math

import torch
from torch import nn
from torchvision.ops import box_convert, nms
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from config import CLASSES, CONF_THRESHOLD, IMG_SIZE, NMS_IOU


def build_model():
    """YOLOv8n pré-entraîné sur COCO, avec une sortie à len(CLASSES) classes.

    La tête de détection a, pour chaque échelle (3), une branche "boîte" et
    une branche "classe". On garde tout, sauf la toute dernière convolution
    de chaque branche "classe" (80 classes COCO) qu'on remplace par une
    convolution neuve à 5 sorties.
    """
    nc = len(CLASSES)
    model = YOLO("yolov8n.pt").model   # DetectionModel, 80 classes
    detect = model.model[-1]           # la tête de détection

    for i, branch in enumerate(detect.cv3):
        old = branch[-1]
        new = nn.Conv2d(old.in_channels, nc, kernel_size=1)
        # Biais initial : faible probabilité de classe partout (comme Ultralytics),
        # sinon les milliers de positions vides donnent une loss énorme au début.
        nn.init.constant_(new.bias, math.log(5 / nc / (IMG_SIZE / detect.stride[i]) ** 2))
        branch[-1] = new

    detect.nc = nc
    detect.no = nc + detect.reg_max * 4
    model.nc = nc
    model.names = dict(enumerate(CLASSES))

    # Tout s'entraîne, sauf la petite couche DFL qui est fixe par construction.
    for name, p in model.named_parameters():
        p.requires_grad = ".dfl" not in name

    # Hyperparamètres par défaut de la loss (poids box 7.5, cls 0.5, dfl 1.5).
    model.args = get_cfg()
    return model


def predict_raw(model, images):
    """Sortie d'inférence (B, 4 + C, N). Ultralytics renvoie parfois un tuple."""
    out = model(images)
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def postprocess(raw, conf_threshold=CONF_THRESHOLD, iou_threshold=NMS_IOU):
    """(B, 4 + C, N) -> pour chaque image : (boîtes xyxy (K, 4), scores (K,), classes (K,))."""
    results = []
    for pred in raw:                                   # pred : (4 + C, N)
        boxes = box_convert(pred[:4].T, "cxcywh", "xyxy")
        scores, classes = pred[4:].max(dim=0)          # meilleure classe par position
        keep = scores > conf_threshold
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
        keep = nms(boxes, scores, iou_threshold)       # une seule boîte par main
        results.append((boxes[keep], scores[keep], classes[keep]))
    return results
