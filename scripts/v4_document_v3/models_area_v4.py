"""v4 Scale-invariant multi-architecture area models (zero leakage, anti-overfitting).

Backbones (all initialized strictly from public pretrained weights):
1. dinov2_vitb14: Self-supervised ViT-B/14 (blocks 0..7 frozen, blocks 8..11 fine-tuned)
   at 308x308 (22x22 spatial patch grid) -> SpatialMultiPool + CLS token.
2. convnext_tiny: ImageNet-1K ConvNeXt-Tiny (early stem+stage0 frozen, drop_path=0.25)
   -> multi-scale stage3 + stage4 SpatialMultiPool.
3. swin_v2_t: ImageNet-1K Swin-V2-T (early stem+stage0 frozen, drop_path=0.25)
   -> multi-scale stage3 + stage4 SpatialMultiPool.

Physics: predicts opening_pixels / WTW_pixels^2 via softplus (no WTW fed to network),
then multiplies by WTW_mm^2.
"""
from __future__ import annotations

import math
from typing import Literal

import timm
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    Swin_V2_T_Weights,
    convnext_tiny,
    swin_v2_t,
)


class SpatialMultiPool(nn.Module):
    """Translation- and scale-friendly spatial pooling: Avg + Max + Learned Spatial Attention."""

    def __init__(self, in_channels: int, proj_channels: int = 256) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False),
            nn.GroupNorm(16, proj_channels),
            nn.GELU(),
        )
        self.attn = nn.Sequential(
            nn.Conv2d(proj_channels, proj_channels // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(proj_channels // 4, 1, kernel_size=1),
        )
        self.out_dim = proj_channels * 3

    def forward(self, feature_map: Tensor) -> Tensor:
        z = self.proj(feature_map)
        avg_pool = F.adaptive_avg_pool2d(z, 1).flatten(1)
        max_pool = F.adaptive_max_pool2d(z, 1).flatten(1)
        weights = self.attn(z).flatten(2).softmax(dim=-1)
        attn_pool = torch.bmm(z.flatten(2), weights.transpose(1, 2)).squeeze(-1)
        return torch.cat((avg_pool, max_pool, attn_pool), dim=1)


class ScaleInvariantAreaNetV4(nn.Module):
    def __init__(
        self,
        backbone: Literal["dinov2_vitb14", "convnext_tiny", "swin_v2_t"],
        *,
        pretrained: bool = True,
        proj_channels: int = 256,
        dropout: float = 0.40,
        init_fraction: float = 0.224,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone

        if backbone == "dinov2_vitb14":
            self.vit = timm.create_model(
                "vit_base_patch14_dinov2.lvd142m",
                pretrained=pretrained,
                num_classes=0,
                dynamic_img_size=True,
                drop_path_rate=0.20,
            )
            # Freeze patch_embed + pos_embed + first 8 of 12 blocks to prevent overfitting on 621 samples
            self.vit.patch_embed.requires_grad_(False)
            if hasattr(self.vit, "pos_embed") and self.vit.pos_embed is not None:
                self.vit.pos_embed.requires_grad_(False)
            if hasattr(self.vit, "cls_token") and self.vit.cls_token is not None:
                self.vit.cls_token.requires_grad_(False)
            for idx in range(8):
                self.vit.blocks[idx].requires_grad_(False)

            self.pool_spatial = SpatialMultiPool(768, proj_channels=proj_channels)
            total_dim = self.pool_spatial.out_dim + 768  # spatial multi-pool + cls token

        elif backbone == "convnext_tiny":
            weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            net = convnext_tiny(weights=weights, stochastic_depth_prob=0.25)
            features = net.features
            self.frozen_stem = nn.Sequential(*list(features[:2]))  # stem + stage0 frozen
            self.frozen_stem.requires_grad_(False)
            self.mid = nn.Sequential(*list(features[2:5]))
            self.stage3 = features[5]  # 384 ch
            self.stage4 = nn.Sequential(features[6], features[7])  # 768 ch
            self.pool3 = SpatialMultiPool(384, proj_channels=proj_channels)
            self.pool4 = SpatialMultiPool(768, proj_channels=proj_channels)
            total_dim = self.pool3.out_dim + self.pool4.out_dim

        elif backbone == "swin_v2_t":
            weights = Swin_V2_T_Weights.IMAGENET1K_V1 if pretrained else None
            net = swin_v2_t(weights=weights)
            features = net.features
            self.frozen_stem = nn.Sequential(*list(features[:2]))  # patch + stage0 frozen
            self.frozen_stem.requires_grad_(False)
            self.mid = nn.Sequential(*list(features[2:5]))
            self.stage3 = features[5]  # 384 ch, BHWC
            self.stage4 = nn.Sequential(features[6], features[7], net.norm)  # 768 ch, BHWC
            self.pool3 = SpatialMultiPool(384, proj_channels=proj_channels)
            self.pool4 = SpatialMultiPool(768, proj_channels=proj_channels)
            total_dim = self.pool3.out_dim + self.pool4.out_dim
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.head = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Dropout(dropout),
            nn.Linear(total_dim, 192),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(192, 1),
        )
        init_raw = math.log(math.expm1(init_fraction))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, init_raw)

    def param_groups(self) -> list[dict]:
        if self.backbone_name == "dinov2_vitb14":
            upper = [p for p in self.vit.parameters() if p.requires_grad]
            head_params = list(self.pool_spatial.parameters()) + list(self.head.parameters())
            return [
                {"params": upper, "lr": 3e-5, "weight_decay": 0.08},
                {"params": head_params, "lr": 3e-4, "weight_decay": 0.05},
            ]
        head_params = list(self.pool3.parameters()) + list(self.pool4.parameters()) + list(self.head.parameters())
        return [
            {"params": list(self.mid.parameters()), "lr": 2e-5, "weight_decay": 0.08},
            {"params": list(self.stage3.parameters()) + list(self.stage4.parameters()), "lr": 7e-5, "weight_decay": 0.08},
            {"params": head_params, "lr": 3e-4, "weight_decay": 0.05},
        ]

    def forward_fraction(self, image: Tensor) -> Tensor:
        x = image
        if self.backbone_name == "dinov2_vitb14":
            if x.shape[-2:] != (308, 308):
                x = F.interpolate(x, size=(308, 308), mode="bilinear", align_corners=False)
            tokens = self.vit.forward_features(x)  # [B, 1 + 22*22, 768]
            cls_tok = tokens[:, 0]
            patch_tok = tokens[:, 1:]  # [B, 484, 768]
            grid = int(round(math.sqrt(patch_tok.shape[1])))
            fmap = patch_tok.transpose(1, 2).reshape(x.shape[0], -1, grid, grid)
            pooled = torch.cat((self.pool_spatial(fmap), cls_tok), dim=1)
        elif self.backbone_name == "convnext_tiny":
            x = self.frozen_stem(x)
            x = self.mid(x)
            f3 = self.stage3(x)
            f4 = self.stage4(f3)
            pooled = torch.cat((self.pool3(f3), self.pool4(f4)), dim=1)
        elif self.backbone_name == "swin_v2_t":
            if x.shape[-2:] != (256, 256):
                x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
            x = self.frozen_stem(x)
            x = self.mid(x)
            f3 = self.stage3(x)
            f4 = self.stage4(f3)
            f3 = f3.permute(0, 3, 1, 2).contiguous()
            f4 = f4.permute(0, 3, 1, 2).contiguous()
            pooled = torch.cat((self.pool3(f3), self.pool4(f4)), dim=1)
        else:
            raise ValueError(self.backbone_name)

        raw = self.head(pooled).squeeze(1)
        return F.softplus(raw, beta=1.0)

    def forward(self, image: Tensor, wtw_mm: Tensor) -> Tensor:
        return self.forward_fraction(image) * wtw_mm.square()
