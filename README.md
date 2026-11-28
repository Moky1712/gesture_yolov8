# YOLOv8n de gestes – HaGRID, boucle PyTorch

Un seul YOLOv8n détecte les mains et reconnaît 5 classes :
`fist, like, palm, peace, no_gesture`.
Ultralytics fournit l'architecture, les poids pré-entraînés et la loss ;
Dataset, DataLoader, boucle d'entraînement et post-traitement sont écrits en PyTorch.

```bash
pip install -r requirements.txt

# 1. Données : échantillon HaGRID 30k en 384p (~1 Go) -> hagrid/
python download_hagrid_sample.py
#    (ou dézipper n'importe quelle version de HaGRID dans hagrid/)
python prepare_hagrid.py          # -> data/train, data/val, data/test

# 2. Entraîner
python train.py --epochs 30

# 3. Tester
python demo.py photo.jpg
python demo.py              # webcam
python plot_metrics.py      # courbes P/R, F1, confusion -> runs/plots/

# 4. Exporter pour la STM32
python export_onnx.py       # -> exports/gesture_yolov8n.onnx
```

Tous les réglages sont dans `config.py`.

## Résultats

`runs/best.pt` évalué sur le split test (724 images), IoU ≥ 0.5,
seuil de confiance 0.4 (`python plot_metrics.py`) :

| classe     | AP@0.5 | Précision | Rappel | F1    |
|------------|--------|-----------|--------|-------|
| fist       | 0.988  | 0.988     | 0.976  | 0.982 |
| like       | 0.982  | 0.968     | 0.968  | 0.968 |
| palm       | 0.973  | 0.995     | 0.973  | 0.984 |
| peace      | 0.976  | 0.972     | 0.972  | 0.972 |
| no_gesture | 0.811  | 0.867     | 0.758  | 0.809 |

**mAP@0.5 : 0.946.** Les quatre gestes sont presque jamais confondus entre eux ;
`no_gesture` est la classe la plus difficile (mains ratées ou détectées à tort).

| Courbe précision / rappel | Précision / rappel / F1 selon le seuil |
|---|---|
| ![Courbe précision / rappel](runs/plots/pr_curve.png) | ![Métriques selon le seuil](runs/plots/vs_confidence.png) |

| Matrice de confusion | Métriques par classe |
|---|---|
| ![Matrice de confusion](runs/plots/confusion_matrix.png) | ![Métriques par classe](runs/plots/per_class.png) |
