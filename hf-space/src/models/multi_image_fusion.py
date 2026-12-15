import torch
from torch import nn


class MultiImageFusion(nn.Module):
    """Fuse RAW projected image features; normalize only after text composition."""
    def __init__(self, dim, mode="mean", max_images=2):
        super().__init__()
        if mode not in {"mean", "attention"}:
            raise ValueError("fusion must be mean or attention")
        self.mode, self.max_images = mode, max_images
        if mode == "attention":
            self.indicators = nn.Parameter(torch.zeros(max_images, dim))
            self.query = nn.Linear(dim, dim, bias=False)
            self.key = nn.Linear(dim, dim, bias=False)

    def forward(self, images, text, mask):
        if images.ndim != 3 or mask.shape != images.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected images [B,M,D], bool mask [B,M]")
        if images.shape[1] > self.max_images or not mask.any(dim=1).all():
            raise ValueError("Each query needs at least one valid image within max_images")
        images = images.masked_fill(~mask[..., None], 0)
        if self.mode == "mean":
            return images.sum(1) / mask.sum(1, keepdim=True)
        keys = self.key(images + self.indicators[:images.shape[1]])
        scores = (keys * self.query(text)[:, None]).sum(-1) / images.shape[-1] ** 0.5
        weights = scores.masked_fill(~mask, -torch.inf).softmax(-1)
        return (images * weights[..., None]).sum(1)
