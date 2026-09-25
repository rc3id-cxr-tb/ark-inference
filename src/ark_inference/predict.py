import argparse
import csv
import logging
from dataclasses import replace
from pathlib import Path

import torch
from tqdm import tqdm

from .config import load_config
from .model import build_model
from .preprocess import batched, open_source

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ark+ multi-label chest X-ray inference")
    parser.add_argument("--images", type=Path, required=True, help="image file, image folder or parquet shard")
    parser.add_argument("--output", type=Path, required=True, help="output CSV")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, help="weights file, overrides the checkpoint path in the config")
    parser.add_argument("--head", help="head name from the config, default from config")
    parser.add_argument("--log", type=Path, help="log file, default next to the CSV")
    parser.add_argument("--limit", type=int, help="process only the first N images not yet done")
    return parser.parse_args()


def read_done(output: Path) -> set[str]:
    if not output.exists():
        return set()
    with output.open(encoding="utf-8", newline="") as f:
        return {row["image"] for row in csv.DictReader(f)}


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.checkpoint:
        cfg = replace(cfg, checkpoint=args.checkpoint.resolve())
    head_name = args.head or cfg.default_head
    head = cfg.heads[head_name]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.log or args.output.with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=log_path, level=logging.INFO, encoding="utf-8", format="%(asctime)s %(message)s")
    torch.manual_seed(cfg.seed)

    done = read_done(args.output)
    total, samples = open_source(args.images, cfg, done, args.limit)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    if cfg.half_precision and device.type == "cuda":
        model = model.half()
    dtype = next(model.parameters()).dtype
    logging.info("head=%s source=%s todo=%d already_done=%d device=%s batch_size=%d", head_name, args.images, total, len(done), device, cfg.batch_size)

    new_file = not args.output.exists()
    finished = 0
    with args.output.open("a", encoding="utf-8", newline="") as f, torch.inference_mode(), tqdm(total=total, desc="predict", unit="img") as bar:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["image", *head.labels])
        for batch in batched(samples, cfg.batch_size):
            ids = [image_id for image_id, _ in batch]
            tensors = torch.stack([tensor for _, tensor in batch]).to(device, dtype)
            probs = torch.sigmoid(model(tensors)[head.index].float()).cpu()
            for image_id, row in zip(ids, probs.tolist()):
                writer.writerow([image_id, *(f"{v:.6f}" for v in row)])
            f.flush()
            finished += len(batch)
            bar.update(len(batch))
            if finished % 100 < cfg.batch_size:
                logging.info("done %d/%d", finished, total)
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
    logging.info("finished %d images, peak GPU memory %.0f MiB", finished, peak)


if __name__ == "__main__":
    main()
