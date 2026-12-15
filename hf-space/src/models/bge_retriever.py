"""BGE-VL CLIP adapter. Uses original raw-feature sum and original processor."""
import re
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from .multi_image_fusion import MultiImageFusion


class BGERetriever(nn.Module):
    def __init__(self, backbone, processor, fusion="mean"):
        super().__init__()
        self.backbone, self.processor = backbone, processor
        self.fusion = MultiImageFusion(backbone.config.projection_dim, fusion)

    @classmethod
    def from_pretrained(cls, model_name, revision, device="cpu", fusion="mean"):
        if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
            raise ValueError("Set an immutable 40-character Hugging Face model revision")
        from transformers import AutoModel, CLIPProcessor
        model = AutoModel.from_pretrained(model_name, revision=revision, trust_remote_code=True)
        # Re-seed non-persistent position_ids left uninitialized by meta-device loading in newer transformers.
        for embeddings in (model.vision_model.embeddings, model.text_model.embeddings):
            if hasattr(embeddings, "position_ids"):
                embeddings.position_ids.copy_(
                    torch.arange(embeddings.position_ids.shape[-1]).expand_as(embeddings.position_ids)
                )
        processor = CLIPProcessor.from_pretrained(model_name, revision=revision)
        return cls(model, processor, fusion).to(device)

    @property
    def device(self):
        return next(self.parameters()).device

    def pixels(self, paths):
        images = []
        for path in paths:
            try:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            except Exception as exc:
                raise ValueError(f"Cannot read image: {path}") from exc
        return self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)

    def tokens(self, instructions):
        tokens = self.processor(text=list(instructions), padding=True, return_tensors="pt")
        limit = self.backbone.config.text_config.max_position_embeddings
        if tokens["input_ids"].shape[1] > limit:
            raise ValueError(f"Instruction exceeds BGE token limit {limit}; shorten explicitly")
        return {k: v.to(self.device) for k, v in tokens.items()}

    def encode_gallery(self, images):
        return F.normalize(self.backbone.get_image_features(pixel_values=images), dim=-1)

    def encode_query(self, reference_images, instruction, image_mask=None, mode="composed"):
        if mode not in {"composed", "image", "text"}:
            raise ValueError("mode must be composed, image, or text")
        text = None if mode == "image" else self.backbone.get_text_features(**instruction)
        if mode == "text":
            return F.normalize(text, dim=-1)
        if reference_images.ndim == 4:
            reference_images = reference_images[:, None]
        b, m = reference_images.shape[:2]
        if image_mask is None:
            image_mask = torch.ones(b, m, dtype=torch.bool, device=self.device)
        if image_mask.shape != (b, m) or image_mask.dtype != torch.bool or not image_mask.any(1).all():
            raise ValueError("Invalid image mask")
        # Do not run padded images through the backbone.
        raw = self.backbone.get_image_features(pixel_values=reference_images[image_mask])
        features = raw.new_zeros(b, m, raw.shape[-1])
        features[image_mask] = raw
        fused = self.fusion(features, text if text is not None else features.mean(1), image_mask)
        return F.normalize(fused if text is None else fused + text, dim=-1)

    def query_from_records(self, records, gallery, mode="composed"):
        if mode not in {"composed", "image", "text"}:
            raise ValueError("mode must be composed, image, or text")
        lengths = [len(q.reference_ids) for q in records]
        if not lengths or min(lengths) < 1 or max(lengths) > 2:
            raise ValueError("Expected one or two references per query")
        tokens = None if mode == "image" else self.tokens([q.instruction for q in records])
        if mode == "text":
            return self.encode_query(None, tokens, mode=mode)
        pixels = self.pixels([gallery[i] for q in records for i in q.reference_ids])
        padded = pixels.new_zeros(len(records), max(lengths), *pixels.shape[1:])
        mask = torch.zeros(len(records), max(lengths), dtype=torch.bool, device=self.device)
        offset = 0
        for index, n in enumerate(lengths):
            padded[index, :n], mask[index, :n] = pixels[offset:offset+n], True
            offset += n
        return self.encode_query(padded, tokens, mask, mode)

    def gallery_features(self, images, patches=False):
        output = self.backbone.vision_model(pixel_values=images, return_dict=True)
        embedding = F.normalize(self.backbone.visual_projection(output.pooler_output), dim=-1)
        return embedding, output.last_hidden_state[:, 1:] if patches else None

    def configure_training(self, policy="projection"):
        if policy not in {"projection", "all", "fusion"}:
            raise ValueError("training policy must be projection, fusion, or all")
        for parameter in self.parameters():
            parameter.requires_grad_(policy == "all")
        if policy == "projection":
            for module in (self.backbone.visual_projection, self.backbone.text_projection):
                module.requires_grad_(True)
        if policy in {"projection", "fusion"}:
            self.fusion.requires_grad_(True)
        if not any(p.requires_grad for p in self.parameters()):
            raise ValueError("No trainable parameters; use attention fusion or another policy")

    def forward(self, references, tokens, mask, targets):
        return self.encode_query(references, tokens, mask), self.encode_gallery(targets)
