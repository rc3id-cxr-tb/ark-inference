import io
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from .config import Config

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def to_tensor(image: Image.Image, cfg: Config) -> torch.Tensor:
    image = image.convert("RGB").resize((cfg.input_size, cfg.input_size))
    array = (np.asarray(image, dtype=np.float32) / 255.0 - cfg.mean) / cfg.std
    return torch.from_numpy(array.transpose(2, 0, 1).astype(np.float32))


def load_image(path: Path, cfg: Config) -> torch.Tensor:
    with Image.open(path) as image:
        return to_tensor(image, cfg)


def list_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def iter_parquet(path: Path, cfg: Config, todo: set[str]) -> Iterator[tuple[str, torch.Tensor]]:
    parquet = pq.ParquetFile(path)
    for group in range(parquet.num_row_groups):
        table = parquet.read_row_group(group, columns=["image_id", "image"]).to_pydict()
        for image_id, image in zip(table["image_id"], table["image"]):
            if image_id in todo:
                with Image.open(io.BytesIO(image["bytes"])) as opened:
                    yield image_id, to_tensor(opened, cfg)


def iter_files(paths: list[Path], cfg: Config) -> Iterator[tuple[str, torch.Tensor]]:
    for path in paths:
        yield str(path), load_image(path, cfg)


def open_source(source: Path, cfg: Config, done: set[str], limit: int | None) -> tuple[int, Iterator[tuple[str, torch.Tensor]]]:
    if source.suffix == ".parquet":
        ids = pq.read_table(source, columns=["image_id"]).column(0).to_pylist()
        todo = [i for i in ids if i not in done][:limit]
        return len(todo), iter_parquet(source, cfg, set(todo))
    todo = [p for p in list_images(source) if str(p) not in done][:limit]
    return len(todo), iter_files(todo, cfg)


def batched(items: Iterator, size: int) -> Iterator[list]:
    while batch := list(islice(items, size)):
        yield batch
