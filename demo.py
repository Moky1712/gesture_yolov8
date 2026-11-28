"""Teste le modèle sur une image ou la webcam.

Usage :
    python demo.py photo.jpg   # écrit demo_result.jpg
    python demo.py             # webcam, q pour quitter
"""
import sys

import cv2
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from config import CLASSES, WEIGHTS
from dataset import letterbox
from model import build_model, postprocess, predict_raw

model = build_model()
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
model.eval()


@torch.no_grad()
def detect(frame_bgr):
    """Retourne une liste de (x1, y1, x2, y2, score, nom_du_geste) en pixels d'origine."""
    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    image, scale = letterbox(image)
    boxes, scores, classes = postprocess(predict_raw(model, TF.to_tensor(image)[None]))[0]
    boxes = boxes / scale  # retour aux pixels de l'image d'origine
    return [(*box.tolist(), score.item(), CLASSES[cls])
            for box, score, cls in zip(boxes, scores, classes)]


def draw(frame_bgr, detections):
    for x1, y1, x2, y2, score, name in detections:
        cv2.rectangle(frame_bgr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame_bgr, f"{name} {score:.2f}", (int(x1), int(y1) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame_bgr


if __name__ == "__main__":
    if len(sys.argv) > 1:
        frame = cv2.imread(sys.argv[1])
        detections = detect(frame)
        print(detections)
        cv2.imwrite("demo_result.jpg", draw(frame, detections))
        print("-> demo_result.jpg")
    else:
        cam = cv2.VideoCapture(0)
        while True:
            ok, frame = cam.read()
            if not ok:
                break
            cv2.imshow("gestes", draw(frame, detect(frame)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cam.release()
        cv2.destroyAllWindows()
