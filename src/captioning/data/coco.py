import json
from pathlib import Path

import pandas as pd


def load_coco_captions(images_dir, annotations_path):
    """
    Load COCO-style captions into a dataframe.

    Expected annotation structure:
    {
        "images": [
            {"id": 1, "file_name": "000000000001.jpg"},
            ...
        ],
        "annotations": [
            {"image_id": 1, "caption": "a man riding a bicycle"},
            ...
        ]
    }

    Returns a dataframe with columns:
    - image_path
    - caption
    """
    images_dir = Path(images_dir)
    annotations_path = Path(annotations_path)

    with open(annotations_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    image_id_to_file = {
        img["id"]: img["file_name"]
        for img in data.get("images", [])
    }

    rows = []
    for ann in data.get("annotations", []):
        image_id = ann["image_id"]
        caption = ann["caption"]

        file_name = image_id_to_file.get(image_id)
        if file_name is None:
            continue

        image_path = images_dir / file_name
        if not image_path.exists():
            continue

        rows.append(
            {
                "image_path": str(image_path),
                "caption": caption,
            }
        )

    return pd.DataFrame(rows)