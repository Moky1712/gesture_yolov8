"""Tous les réglages du projet, au même endroit."""
from pathlib import Path

# --- Classes ----------------------------------------------------------------
# Indice dans la liste = indice de classe (sortie du modèle, code C sur la carte).
# Les noms sont ceux des dossiers / labels de HaGRID.
CLASSES = ["fist", "like", "palm", "peace", "no_gesture"]

# --- Modèle -----------------------------------------------------------------
IMG_SIZE = 256   # entrée 256x256 (multiple de 32, exigé par YOLOv8)

# --- Détection --------------------------------------------------------------
CONF_THRESHOLD = 0.4   # score minimum pour garder une boîte
NMS_IOU = 0.5          # deux boîtes qui se recouvrent plus que ça = la même main

# --- Chemins ----------------------------------------------------------------
ROOT = Path(__file__).parent
HAGRID_DIR = ROOT / "hagrid"  # HaGRID dézippé ici, n'importe quelle arborescence
DATA_DIR = ROOT / "data"   # données préparées (images réduites + labels.json)
PREP_SIZE = 320            # côté max des images préparées (> IMG_SIZE)
WEIGHTS = ROOT / "runs" / "best.pt"
ONNX_PATH = ROOT / "exports" / "gesture_yolov8n.onnx"
