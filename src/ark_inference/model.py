import numpy as np
import torch
from timm.models.swin_transformer import SwinTransformer
from torch import nn

from .config import Config

NUMPY_SCALAR_GLOBALS = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]


class ArkSwin(SwinTransformer):
    def __init__(self, head_sizes: list[int], projector_features: int, **kwargs):
        super().__init__(**kwargs)
        self.projector = nn.Linear(self.num_features, projector_features)
        self.omni_heads = nn.ModuleList(nn.Linear(projector_features, n) for n in head_sizes)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.projector(self.forward_features(x))
        return [head(x) for head in self.omni_heads]


def build_model(cfg: Config) -> ArkSwin:
    head_sizes = [len(h.labels) for h in sorted(cfg.heads.values(), key=lambda h: h.index)]
    model = ArkSwin(
        head_sizes,
        cfg.projector_features,
        img_size=cfg.input_size,
        patch_size=4,
        window_size=12,
        embed_dim=192,
        depths=(2, 2, 18, 2),
        num_heads=(6, 12, 24, 48),
    )
    with torch.serialization.safe_globals(NUMPY_SCALAR_GLOBALS):
        state = torch.load(cfg.checkpoint, map_location="cpu", weights_only=True)[cfg.checkpoint_key]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    incompatible = model.load_state_dict(state, strict=False)
    unexpected = [k for k in incompatible.unexpected_keys if k not in ("head.weight", "head.bias")]
    missing = [k for k in incompatible.missing_keys if "attn_mask" not in k]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch, missing={missing}, unexpected={unexpected}")
    return model.eval()
