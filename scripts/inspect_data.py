"""Check shapes, label ranges and official split counts without model training."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    config = json.loads((ROOT / "config/study.json").read_text())
    rows = []
    with np.load(ROOT / "data/raw/bloodmnist.npz", allow_pickle=False) as dataset:
        for split, expected in config["split_sizes"].items():
            images = dataset[f"{split}_images"]
            labels = dataset[f"{split}_labels"]
            if images.shape != (expected, *config["image_shape"]) or images.dtype != np.uint8:
                raise ValueError(f"Unexpected {split} image shape or dtype: {images.shape}, {images.dtype}")
            if labels.shape != (expected, 1) or not np.issubdtype(labels.dtype, np.integer):
                raise ValueError(f"Unexpected {split} label shape or dtype")
            if labels.min() < 0 or labels.max() >= len(config["labels"]):
                raise ValueError(f"Invalid labels in {split}")
            counts = np.bincount(labels.ravel(), minlength=len(config["labels"]))
            for index, name in enumerate(config["labels"]):
                rows.append([split, index, name, int(counts[index])])
            print(f"{split}: {expected:,} images; shape {images.shape}; labels OK")
    output = ROOT / "results/data-summary.tsv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["split", "label", "cell_type", "count"])
        writer.writerows(rows)
    print("OK: all three splits validated. Wrote results/data-summary.tsv")

if __name__ == "__main__":
    main()
