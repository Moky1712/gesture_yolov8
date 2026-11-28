"""Convertit HaGRID (complet ou échantillon) en un petit dataset prêt pour l'entraînement.

Fonctionne quelle que soit l'organisation des dossiers dans hagrid/ :
    - les annotations = tous les fichiers .json trouvés dans hagrid/ (et sous-dossiers),
      au format HaGRID : {"<id>": {"bboxes": [[x, y, w, h], ...], "labels": [...], "user_id": ...}}
      avec x, y = coin haut-gauche, tout normalisé entre 0 et 1 ;
    - les images = tous les .jpg trouvés dans hagrid/, retrouvés par leur nom (= <id>).

Découpage train / val / test : par personne (user_id), 80 / 10 / 10 %.
Une même personne n'est jamais à la fois en train et en val, sinon le score
de validation serait trop optimiste.

On ne garde que les images dont TOUTES les mains sont dans CLASSES : une main
d'un autre geste (ex. "call") non annotée apprendrait au modèle qu'il n'y a rien là.

Sortie :
    data/<split>/images/<id>.jpg   images réduites (côté max PREP_SIZE)
    data/<split>/labels.json       [{"file", "boxes": [[x1, y1, x2, y2], ...], "labels": [indices]}]

Usage : python prepare_hagrid.py [--max-per-file 3000]
"""
import argparse
import json
import zlib

from PIL import Image

from config import CLASSES, DATA_DIR, HAGRID_DIR, PREP_SIZE


def split_of(user_id):
    """Toujours le même split pour une même personne (hash déterministe)."""
    bucket = zlib.crc32(str(user_id).encode()) % 10
    return "train" if bucket < 8 else "val" if bucket == 8 else "test"


def convert_annotation(annotation):
    """HaGRID (x, y, w, h) -> nos (x1, y1, x2, y2). None si une main est hors CLASSES."""
    boxes, labels = [], []
    for (x, y, w, h), label in zip(annotation["bboxes"], annotation["labels"]):
        if label not in CLASSES:
            return None
        boxes.append([x, y, x + w, y + h])
        labels.append(CLASSES.index(label))
    return (boxes, labels) if boxes else None


def main(max_per_file):
    images = {p.stem: p for p in HAGRID_DIR.rglob("*.jpg")}
    json_files = sorted(HAGRID_DIR.rglob("*.json"))
    print(f"{len(images)} images et {len(json_files)} fichiers json trouvés dans {HAGRID_DIR}")

    records = {"train": [], "val": [], "test": []}
    for split in records:
        (DATA_DIR / split / "images").mkdir(parents=True, exist_ok=True)

    for json_file in json_files:
        annotations = json.loads(json_file.read_text())
        kept = 0
        for image_id, annotation in annotations.items():
            if max_per_file and kept >= max_per_file:
                break
            if not isinstance(annotation, dict) or "bboxes" not in annotation:
                continue  # pas un fichier d'annotations HaGRID
            converted = convert_annotation(annotation)
            if converted is None or image_id not in images:
                continue
            boxes, labels = converted
            split = split_of(annotation.get("user_id", image_id))

            image = Image.open(images[image_id]).convert("RGB")
            image.thumbnail((PREP_SIZE, PREP_SIZE))  # garde les proportions
            image.save(DATA_DIR / split / "images" / f"{image_id}.jpg", quality=90)
            # Les boîtes sont normalisées : un redimensionnement ne les change pas.
            records[split].append({"file": f"{image_id}.jpg", "boxes": boxes, "labels": labels})
            kept += 1
        if kept:
            print(f"  {json_file.name}: {kept} images gardées")

    for split, recs in records.items():
        (DATA_DIR / split / "labels.json").write_text(json.dumps(recs))
        counts = [0] * len(CLASSES)
        for record in recs:
            for label in record["labels"]:
                counts[label] += 1
        print(f"[{split}] {len(recs)} images | mains par classe : "
              + ", ".join(f"{c} {n}" for c, n in zip(CLASSES, counts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-file", type=int, default=None,
                        help="limite d'images par fichier json (pour des essais rapides)")
    main(parser.parse_args().max_per_file)
