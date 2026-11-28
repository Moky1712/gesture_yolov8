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
