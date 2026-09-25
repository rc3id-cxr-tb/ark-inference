import argparse
import io
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

from .config import load_config

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
LIST_FILES = {"train": "Xray14_train_official.txt", "val": "Xray14_val_official.txt", "test": "Xray14_test_official.txt"}


def normalize(name: str) -> str:
    return name.lower().replace("_", " ").strip()


def read_list(path: Path, n_labels: int) -> dict[str, list[int]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        rows[parts[0]] = [int(v) for v in parts[1:1 + n_labels]]
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check a ChestX-ray14 parquet shard against the official split lists")
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--lists-dir", type=Path, required=True, help="folder with the Xray14 train, val and test lists")
    parser.add_argument("--output", type=Path, required=True, help="report JSON")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = load_config(args.config).heads["chestxray14"].labels
    label_index = {normalize(name): i for i, name in enumerate(labels)}
    lists = {split: read_list(args.lists_dir / file, len(labels)) for split, file in LIST_FILES.items()}

    parquet = pq.ParquetFile(args.shard)
    ids, shard_labels, patients, views = [], [], set(), Counter()
    formats = Counter()
    unmatched = Counter()
    for group in tqdm(range(parquet.num_row_groups), desc="check", unit="row group"):
        table = parquet.read_row_group(group, columns=["image", "image_id", "label_names", "patient_id", "view_position"]).to_pydict()
        for image, image_id, names, patient, view in zip(table["image"], table["image_id"], table["label_names"], table["patient_id"], table["view_position"]):
            with Image.open(io.BytesIO(image["bytes"])) as opened:
                formats[f"{opened.format} {opened.mode} {opened.size[0]}x{opened.size[1]}"] += 1
            vector = [0] * len(labels)
            for name in names:
                key = normalize(name)
                if key in label_index:
                    vector[label_index[key]] = 1
                elif key != "no finding":
                    unmatched[name] += 1
            ids.append(image_id)
            shard_labels.append(vector)
            patients.add(patient)
            views[view] += 1

    names = [f"{image_id}.png" for image_id in ids]
    membership = {split: sum(name in rows for name in names) for split, rows in lists.items()}
    in_test = [name for name in names if name in lists["test"]]
    agree = sum(shard_labels[i] == lists["test"][name] for i, name in enumerate(names) if name in lists["test"])
    positives = {label: sum(vec[i] for vec in shard_labels) for i, label in enumerate(labels)}
    no_finding = sum(not any(vec) for vec in shard_labels)

    report = {
        "shard": str(args.shard),
        "images": len(ids),
        "unique_images": len(set(ids)),
        "patients": len(patients),
        "view_position": dict(views),
        "in_official_list": membership,
        "labels_identical_to_test_list": agree,
        "image_encoding": dict(formats),
        "positives_per_label": positives,
        "no_finding": no_finding,
        "unmatched_label_names": dict(unmatched),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
