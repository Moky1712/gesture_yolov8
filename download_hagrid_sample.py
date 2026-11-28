"""Télécharge l'échantillon HaGRID 30k en 384p (~1 Go) et le dézippe dans hagrid/.

Source : https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p (licence CC BY-SA 4.0)
Nécessite : pip install huggingface_hub

Usage : python download_hagrid_sample.py
"""
import zipfile

from huggingface_hub import hf_hub_download

from config import HAGRID_DIR

HAGRID_DIR.mkdir(exist_ok=True)
zip_path = hf_hub_download("cj-mills/hagrid-sample-30k-384p", "hagrid-sample-30k-384p.zip",
                           repo_type="dataset", local_dir=HAGRID_DIR)
print(f"Dézippage de {zip_path} ...")
with zipfile.ZipFile(zip_path) as z:
    z.extractall(HAGRID_DIR)
print(f"OK -> {HAGRID_DIR}  (lancer ensuite : python prepare_hagrid.py)")
