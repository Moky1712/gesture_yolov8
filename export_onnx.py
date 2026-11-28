"""Exporte le modèle en ONNX (float32), prêt pour la quantification INT8.

Sortie ONNX : (1, 9, 1344) = pour chaque position [cx, cy, w, h, 5 scores de classe].
Les boîtes sont divisées par 256 pour être entre 0 et 1 comme les scores :
sans ça, un même tenseur INT8 devrait couvrir 0-256 et 0-1, et les scores
perdraient presque toute leur précision.
Le seuil et le NMS seront faits en C sur la carte (voir postprocess() dans model.py).

Usage : python export_onnx.py
"""
import torch
from torch import nn

from config import IMG_SIZE, ONNX_PATH, WEIGHTS
from model import build_model, predict_raw


class ExportModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        y = predict_raw(self.model, x)                        # (1, 4 + C, N)
        return torch.cat([y[:, :4] / IMG_SIZE, y[:, 4:]], dim=1)


model = build_model()
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
model.eval()

ONNX_PATH.parent.mkdir(exist_ok=True)
torch.onnx.export(ExportModel(model), torch.zeros(1, 3, IMG_SIZE, IMG_SIZE), ONNX_PATH,
                  input_names=["image"], output_names=["detections"],
                  opset_version=13, dynamo=False)
print(f"-> {ONNX_PATH}")
