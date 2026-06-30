# """
# arch.py — Multi-backbone CBAM Fusion architecture

# Three backbone options, all sharing the same pipeline:
#   "resnet50"   — CBAM_ResNet50_Fusion  (your established baseline)
#   "swin_b"     — CBAM_SwinB_Fusion     (Swin-B, novel combination)
#   "convnext_b" — CBAM_ConvNeXtB_Fusion (ConvNeXt-Base, novel combination)

# All models return: (logits, aux_logits, proj_features)
#   logits        : (B, num_classes)   main classification
#   aux_logits    : (B, num_classes)   auxiliary classifier (low branch)
#   proj_features : (B, proj_dim*2)    for triplet loss ONLY

# Shared pipeline across all backbones:
#   - Low-level branch  : mid-level features -> 1x1 conv -> 512-dim -> SE gate
#   - High-level branch : deep features -> CBAM -> GeM pooling
#   - Attention-weighted fusion gate
#   - DeWi multi-level projector heads for triplet loss
#   - Adaptive loss scalars (DAM-Net)

# Channel sizes per backbone:
#   ResNet50   : low=1024ch (Layer3),  high=2048ch (Layer4)
#   Swin-B     : low=512ch  (Stage2),  high=1024ch (Stage3)
#   ConvNeXt-B : low=512ch  (Stage2),  high=1024ch (Stage3)
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torchvision import models
# import timm


# # ---------------------------------------------------------------
# # Shared building blocks
# # ---------------------------------------------------------------

# class ChannelAttention(nn.Module):
#     def __init__(self, in_planes, ratio=16):
#         super().__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
#         self.fc = nn.Sequential(
#             nn.Conv2d(in_planes, max(in_planes // ratio, 1), 1, bias=False),
#             nn.ReLU(),
#             nn.Conv2d(max(in_planes // ratio, 1), in_planes, 1, bias=False)
#         )
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         return self.sigmoid(
#             self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x))
#         )


# class SpatialAttention(nn.Module):
#     def __init__(self, kernel_size=7):
#         super().__init__()
#         self.conv1   = nn.Conv2d(2, 1, kernel_size,
#                                  padding=kernel_size // 2, bias=False)
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         avg_out = torch.mean(x, dim=1, keepdim=True)
#         max_out, _ = torch.max(x, dim=1, keepdim=True)
#         return self.sigmoid(
#             self.conv1(torch.cat([avg_out, max_out], dim=1))
#         )


# class GeMPooling(nn.Module):
#     """Generalized Mean Pooling — learned exponent p."""
#     def __init__(self, p=3.0, eps=1e-6):
#         super().__init__()
#         self.p   = nn.Parameter(torch.ones(1) * p)
#         self.eps = eps

#     def forward(self, x):
#         return F.adaptive_avg_pool2d(
#             x.clamp(min=self.eps).pow(self.p), (1, 1)
#         ).pow(1.0 / self.p)


# class ProjectorHead(nn.Module):
#     """
#     DeWi-style projector: maps features to a separate embedding space
#     used ONLY for triplet loss.  Architecture: Linear->BN->ReLU x2 -> Linear
#     """
#     def __init__(self, in_dim, out_dim=256):
#         super().__init__()
#         mid_dim = max(in_dim // 2, out_dim * 2)
#         self.net = nn.Sequential(
#             nn.Linear(in_dim, mid_dim, bias=False),
#             nn.BatchNorm1d(mid_dim),
#             nn.ReLU(),
#             nn.Linear(mid_dim, out_dim, bias=False),
#             nn.BatchNorm1d(out_dim),
#             nn.ReLU(),
#             nn.Linear(out_dim, out_dim)
#         )

#     def forward(self, x):
#         return self.net(x)


# def _make_fusion_head(high_dim, low_dim, num_classes, proj_dim):
#     """
#     Builds all the shared head components given backbone channel sizes.
#     Returns a dict of nn.Module objects used by all three model classes.
#     """
#     fused_dim = high_dim + low_dim
#     return dict(
#         low_level_gate = nn.Sequential(
#             nn.Linear(low_dim, max(low_dim // 8, 32)),
#             nn.ReLU(),
#             nn.Linear(max(low_dim // 8, 32), low_dim),
#             nn.Sigmoid()
#         ),
#         aux_fc         = nn.Linear(low_dim, num_classes),
#         ca             = ChannelAttention(high_dim),
#         sa             = SpatialAttention(),
#         gem            = GeMPooling(p=3.0),
#         fusion_gate    = nn.Sequential(
#             nn.Linear(fused_dim, 256),
#             nn.ReLU(),
#             nn.Linear(256, 2),
#             nn.Softmax(dim=1)
#         ),
#         dropout        = nn.Dropout(0.3),
#         fc             = nn.Linear(fused_dim, num_classes),
#         proj_high      = ProjectorHead(in_dim=high_dim, out_dim=proj_dim),
#         proj_low       = ProjectorHead(in_dim=low_dim,  out_dim=proj_dim),
#     )


# def _fusion_forward(self, feat_low_raw, feat_high_raw):
#     """
#     Shared forward logic for the fusion head.
#     Called by all three model classes after extracting backbone features.

#     Args:
#         feat_low_raw  : (B, low_dim)   flat low-level features
#         feat_high_raw : (B, high_dim)  flat high-level features (post-GeM)

#     Returns:
#         logits, aux_logits, proj_features
#     """
#     # Low-level branch
#     gate           = self.low_level_gate(feat_low_raw)
#     feat_low_gated = feat_low_raw * gate
#     aux_logits     = self.aux_fc(feat_low_gated)          # before dropout

#     # Triplet projectors — before dropout for clean gradients
#     z_high        = self.proj_high(feat_high_raw)
#     z_low         = self.proj_low(feat_low_gated)
#     proj_features = torch.cat([z_high, z_low], dim=1)    # (B, proj_dim*2)

#     # Dropout for classifier path
#     feat_high_d = self.dropout(feat_high_raw)
#     feat_low_d  = self.dropout(feat_low_gated)

#     # Attention-weighted fusion
#     concat   = torch.cat([feat_high_d, feat_low_d], dim=1)
#     weights  = self.fusion_gate(concat)
#     combined = torch.cat([
#         feat_high_d * weights[:, 0:1],
#         feat_low_d  * weights[:, 1:2]
#     ], dim=1)

#     logits = self.fc(combined)
#     return logits, aux_logits, proj_features


# # ---------------------------------------------------------------
# # Model 1: ResNet50 backbone (your established pipeline)
# # ---------------------------------------------------------------

# class CBAM_ResNet50_Fusion(nn.Module):
#     """
#     ResNet50 backbone.
#     Branch point: Layer3 (1024ch) and Layer4 (2048ch).
#     Fused dim: 1024 + 512 projected = 2048 + 512 = 2560
#     """
#     LOW_DIM  = 512    # after 1x1 projection from 1024
#     HIGH_DIM = 2048

#     def __init__(self, num_classes=102, proj_dim=256):
#         super().__init__()

#         resnet = models.resnet50(weights='ResNet50_Weights.IMAGENET1K_V1')
#         self.initial_layers = nn.Sequential(*list(resnet.children())[:6])
#         self.layer3          = resnet.layer3   # -> 1024ch
#         self.layer4          = resnet.layer4   # -> 2048ch

#         # 1x1 projection for low-level branch
#         self.low_level_projector = nn.Sequential(
#             nn.Conv2d(1024, self.LOW_DIM, kernel_size=1, bias=False),
#             nn.BatchNorm2d(self.LOW_DIM),
#             nn.ReLU(),
#             nn.AdaptiveAvgPool2d((1, 1))
#         )

#         # Shared fusion head components
#         head = _make_fusion_head(self.HIGH_DIM, self.LOW_DIM,
#                                   num_classes, proj_dim)
#         for name, module in head.items():
#             setattr(self, name, module)

#         self.log_sigma_ce  = nn.Parameter(torch.zeros(1))
#         self.log_sigma_aux = nn.Parameter(torch.zeros(1))

#     def forward(self, x):
#         x = self.initial_layers(x)

#         l3_feat      = self.layer3(x)
#         feat_low_raw = torch.flatten(
#             self.low_level_projector(l3_feat), 1
#         )  # (B, 512)

#         x4           = self.layer4(l3_feat)
#         x4           = self.ca(x4) * x4
#         x4           = self.sa(x4) * x4
#         feat_high_raw = torch.flatten(self.gem(x4), 1)   # (B, 2048)

#         return _fusion_forward(self, feat_low_raw, feat_high_raw)


# # ---------------------------------------------------------------
# # Model 2: Swin-B backbone (novel — not tried on IP102 with this pipeline)
# # ---------------------------------------------------------------

# class CBAM_SwinB_Fusion(nn.Module):
#     """
#     Swin Transformer Base backbone.
#     Stage 2 output: 512ch  -> low-level branch (keep as-is, no projection needed)
#     Stage 3 output: 1024ch -> high-level branch with CBAM

#     Swin features are (B, H, W, C) — permuted to (B, C, H, W) before CBAM.
#     Fused dim: 512 + 512 = 1024  (low branch stays at 512, high projected to 1024)
#     Actual fused dim: 512 + 1024 = 1536
#     """
#     LOW_DIM  = 512    # Swin-B Stage2 output channels (no projection needed)
#     HIGH_DIM = 1024   # Swin-B Stage3 output channels

#     def __init__(self, num_classes=102, proj_dim=256):
#         super().__init__()

#         # features_only=True: returns list of spatial feature maps per stage
#         # out_indices=(2,3): Stage2 (512ch) and Stage3 (1024ch)
#         self.backbone = timm.create_model(
#             'swin_base_patch4_window7_224',
#             pretrained=True,
#             features_only=True,
#             out_indices=(2, 3)
#         )

#         # Swin Stage2 is 512ch — no projection needed, use directly
#         # We add BN to normalise before the gate
#         self.low_level_bn = nn.Sequential(
#             nn.AdaptiveAvgPool2d((1, 1)),   # spatial pooling
#             nn.Flatten(),
#             nn.LayerNorm(self.LOW_DIM)
#         )

#         # Shared fusion head
#         head = _make_fusion_head(self.HIGH_DIM, self.LOW_DIM,
#                                   num_classes, proj_dim)
#         for name, module in head.items():
#             setattr(self, name, module)

#         self.log_sigma_ce  = nn.Parameter(torch.zeros(1))
#         self.log_sigma_aux = nn.Parameter(torch.zeros(1))

#     def forward(self, x):
#         # Swin returns list [(B,H,W,C), (B,H,W,C)]
#         feats = self.backbone(x)

#         # Stage2: (B, H, W, 512) -> (B, 512, H, W) -> pool -> (B, 512)
#         l3_spatial = feats[0].permute(0, 3, 1, 2).contiguous()
#         feat_low_raw = self.low_level_bn(l3_spatial)   # (B, 512)

#         # Stage3: (B, H, W, 1024) -> (B, 1024, H, W) -> CBAM -> GeM
#         l4_spatial    = feats[1].permute(0, 3, 1, 2).contiguous()
#         l4_spatial    = self.ca(l4_spatial) * l4_spatial
#         l4_spatial    = self.sa(l4_spatial) * l4_spatial
#         feat_high_raw = torch.flatten(self.gem(l4_spatial), 1)  # (B, 1024)

#         return _fusion_forward(self, feat_low_raw, feat_high_raw)


# # ---------------------------------------------------------------
# # Model 3: ConvNeXt-Base backbone (novel — pure CNN alternative to Swin)
# # ---------------------------------------------------------------

# class CBAM_ConvNeXtB_Fusion(nn.Module):
#     """
#     ConvNeXt-Base backbone.
#     Stage 2 output: 512ch  -> low-level branch
#     Stage 3 output: 1024ch -> high-level branch with CBAM

#     ConvNeXt features are already (B, C, H, W) — no permutation needed.
#     Fused dim: 512 + 1024 = 1536
#     """
#     LOW_DIM  = 512    # ConvNeXt-B Stage2 output channels
#     HIGH_DIM = 1024   # ConvNeXt-B Stage3 output channels

#     def __init__(self, num_classes=102, proj_dim=256):
#         super().__init__()

#         # ConvNeXt returns (B, C, H, W) directly — much simpler than Swin
#         self.backbone = timm.create_model(
#             'convnext_base',
#             pretrained=True,
#             features_only=True,
#             out_indices=(2, 3)
#         )

#         # ConvNeXt Stage2 is 512ch — pool and normalise
#         self.low_level_pool = nn.Sequential(
#             nn.AdaptiveAvgPool2d((1, 1)),
#             nn.Flatten(),
#             nn.LayerNorm(self.LOW_DIM)
#         )

#         # Shared fusion head
#         head = _make_fusion_head(self.HIGH_DIM, self.LOW_DIM,
#                                   num_classes, proj_dim)
#         for name, module in head.items():
#             setattr(self, name, module)

#         self.log_sigma_ce  = nn.Parameter(torch.zeros(1))
#         self.log_sigma_aux = nn.Parameter(torch.zeros(1))

#     def forward(self, x):
#         # ConvNeXt returns [(B,512,H,W), (B,1024,H,W)]
#         feats = self.backbone(x)

#         # Stage2 -> low branch
#         feat_low_raw = self.low_level_pool(feats[0])   # (B, 512)

#         # Stage3 -> high branch with CBAM
#         l4           = self.ca(feats[1]) * feats[1]
#         l4           = self.sa(l4) * l4
#         feat_high_raw = torch.flatten(self.gem(l4), 1)  # (B, 1024)

#         return _fusion_forward(self, feat_low_raw, feat_high_raw)


# # ---------------------------------------------------------------
# # Factory function — used by main.py
# # ---------------------------------------------------------------

# def get_model(num_classes=102, backbone="resnet50"):
#     """
#     Args:
#         num_classes : number of output classes
#         backbone    : "resnet50" | "swin_b" | "convnext_b"

#     Returns:
#         model instance
#     """
#     backbone = backbone.lower().strip()

#     if backbone == "resnet50":
#         return CBAM_ResNet50_Fusion(num_classes)
#     elif backbone == "swin_b":
#         return CBAM_SwinB_Fusion(num_classes)
#     elif backbone == "convnext_b":
#         return CBAM_ConvNeXtB_Fusion(num_classes)
#     else:
#         raise ValueError(
#             f"Unknown backbone '{backbone}'. "
#             f"Choose from: 'resnet50', 'swin_b', 'convnext_b'"
#         )




"""
arch.py — Multi-backbone CBAM Fusion

Three backbone options:
  "resnet50"   — CBAM_ResNet50_Fusion  (established baseline)
  "swin_b"     — CBAM_SwinB_Fusion     (Swin-B with dynamic window)
  "convnext_b" — CBAM_ConvNeXtB_Fusion (ConvNeXt-Base)

All return: (logits, aux_logits, proj_features)

KEY FIX for Swin-B:
  swin_base_patch4_window7_224 has a hard-coded img_size=224 assertion
  in its patch embedding. At 448px this crashes with:
    AssertionError: Input height (448) doesn't match model (224)

  Fix: use img_size=0 (or dynamic_img_size=True in newer timm) to
  disable the assertion, allowing arbitrary input sizes.
  The window attention still works correctly — Swin partitions the
  feature map into windows regardless of input resolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm


# ---------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, max(in_planes // ratio, 1), 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(max(in_planes // ratio, 1), in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(
            self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x))
        )


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1   = nn.Conv2d(2, 1, kernel_size,
                                 padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(
            self.conv1(torch.cat([avg_out, max_out], dim=1))
        )


class GeMPooling(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p   = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.adaptive_avg_pool2d(
            x.clamp(min=self.eps).pow(self.p), (1, 1)
        ).pow(1.0 / self.p)


class ProjectorHead(nn.Module):
    """DeWi-style projector for triplet loss space only."""
    def __init__(self, in_dim, out_dim=256):
        super().__init__()
        mid_dim = max(in_dim // 2, out_dim * 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, mid_dim, bias=False),
            nn.BatchNorm1d(mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, out_dim, bias=False),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)


def _make_head(high_dim, low_dim, num_classes, proj_dim):
    """Builds shared head components for all model classes."""
    fused_dim = high_dim + low_dim
    return dict(
        low_level_gate = nn.Sequential(
            nn.Linear(low_dim, max(low_dim // 8, 32)),
            nn.ReLU(),
            nn.Linear(max(low_dim // 8, 32), low_dim),
            nn.Sigmoid()
        ),
        aux_fc      = nn.Linear(low_dim, num_classes),
        ca          = ChannelAttention(high_dim),
        sa          = SpatialAttention(),
        gem         = GeMPooling(p=3.0),
        fusion_gate = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Softmax(dim=1)
        ),
        dropout     = nn.Dropout(0.3),
        fc          = nn.Linear(fused_dim, num_classes),
        proj_high   = ProjectorHead(in_dim=high_dim, out_dim=proj_dim),
        proj_low    = ProjectorHead(in_dim=low_dim,  out_dim=proj_dim),
    )


def _forward_head(self, feat_low_raw, feat_high_raw):
    """
    Shared forward logic for all model classes.
    feat_low_raw  : (B, low_dim)
    feat_high_raw : (B, high_dim)
    Returns: logits, aux_logits, proj_features
    """
    # SE gate on low branch
    gate           = self.low_level_gate(feat_low_raw)
    feat_low_gated = feat_low_raw * gate
    aux_logits     = self.aux_fc(feat_low_gated)          # before dropout

    # Triplet projectors — BEFORE dropout for clean gradient signal
    z_high        = self.proj_high(feat_high_raw)
    z_low         = self.proj_low(feat_low_gated)
    proj_features = torch.cat([z_high, z_low], dim=1)

    # Dropout for classifier path
    feat_high_d = self.dropout(feat_high_raw)
    feat_low_d  = self.dropout(feat_low_gated)

    # Attention-weighted fusion
    concat   = torch.cat([feat_high_d, feat_low_d], dim=1)
    weights  = self.fusion_gate(concat)
    combined = torch.cat([
        feat_high_d * weights[:, 0:1],
        feat_low_d  * weights[:, 1:2]
    ], dim=1)

    logits = self.fc(combined)
    return logits, aux_logits, proj_features


# ---------------------------------------------------------------
# Model 1: ResNet50
# ---------------------------------------------------------------

class CBAM_ResNet50_Fusion(nn.Module):
    """ResNet50: Layer3=1024ch (low), Layer4=2048ch (high). Fused=2560."""
    LOW_DIM  = 512
    HIGH_DIM = 2048

    def __init__(self, num_classes=102, proj_dim=256):
        super().__init__()
        resnet = models.resnet50(weights='ResNet50_Weights.IMAGENET1K_V1')
        self.initial_layers      = nn.Sequential(*list(resnet.children())[:6])
        self.layer3              = resnet.layer3
        self.layer4              = resnet.layer4
        self.low_level_projector = nn.Sequential(
            nn.Conv2d(1024, self.LOW_DIM, 1, bias=False),
            nn.BatchNorm2d(self.LOW_DIM),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        for name, module in _make_head(
                self.HIGH_DIM, self.LOW_DIM, num_classes, proj_dim).items():
            setattr(self, name, module)
        self.log_sigma_ce  = nn.Parameter(torch.zeros(1))
        self.log_sigma_aux = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x             = self.initial_layers(x)
        l3            = self.layer3(x)
        feat_low_raw  = torch.flatten(self.low_level_projector(l3), 1)
        l4            = self.layer4(l3)
        l4            = self.ca(l4) * l4
        l4            = self.sa(l4) * l4
        feat_high_raw = torch.flatten(self.gem(l4), 1)
        return _forward_head(self, feat_low_raw, feat_high_raw)


# ---------------------------------------------------------------
# Model 2: Swin-B
# ---------------------------------------------------------------

class CBAM_SwinB_Fusion(nn.Module):
    """
    Swin-B: Stage2=512ch (low), Stage3=1024ch (high). Fused=1536.

    KEY FIX: dynamic_img_size=True disables the hard-coded img_size
    assertion in the patch embedding, allowing 448px input at epoch 65+.
    Without this, training crashes with:
      AssertionError: Input height (448) doesn't match model (224)

    The window attention itself handles arbitrary spatial sizes correctly
    as long as the feature map is divisible by window_size (7).
    At 448px input: feature map = 14x14, windows = 2x2 grid of 7x7.
    At 224px input: feature map = 7x7,  windows = 1x1 grid of 7x7.
    Both work correctly.
    """
    LOW_DIM  = 512
    HIGH_DIM = 1024

    def __init__(self, num_classes=102, proj_dim=256):
        super().__init__()
        self.backbone = timm.create_model(
            'swin_base_patch4_window7_224',
            pretrained=True,
            features_only=True,
            out_indices=(2, 3),
            dynamic_img_size=True,   # KEY: disables hard-coded size assertion
        )
        # Low branch normalisation
        self.low_level_bn = nn.LayerNorm(self.LOW_DIM)

        for name, module in _make_head(
                self.HIGH_DIM, self.LOW_DIM, num_classes, proj_dim).items():
            setattr(self, name, module)
        self.log_sigma_ce  = nn.Parameter(torch.zeros(1))
        self.log_sigma_aux = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        feats = self.backbone(x)   # [(B,H,W,512), (B,H,W,1024)]

        # Stage2 -> (B,512,H,W) -> pool -> (B,512)
        l3_spatial   = feats[0].permute(0, 3, 1, 2).contiguous()
        feat_low_raw = self.low_level_bn(
            torch.flatten(F.adaptive_avg_pool2d(l3_spatial, (1, 1)), 1)
        )

        # Stage3 -> (B,1024,H,W) -> CBAM -> GeM -> (B,1024)
        l4_spatial    = feats[1].permute(0, 3, 1, 2).contiguous()
        l4_spatial    = self.ca(l4_spatial) * l4_spatial
        l4_spatial    = self.sa(l4_spatial) * l4_spatial
        feat_high_raw = torch.flatten(self.gem(l4_spatial), 1)

        return _forward_head(self, feat_low_raw, feat_high_raw)


# ---------------------------------------------------------------
# Model 3: ConvNeXt-Base
# ---------------------------------------------------------------

class CBAM_ConvNeXtB_Fusion(nn.Module):
    """
    ConvNeXt-B: Stage2=512ch (low), Stage3=1024ch (high). Fused=1536.
    ConvNeXt features are (B,C,H,W) — no permutation needed.
    Also supports arbitrary resolution natively.
    """
    LOW_DIM  = 512
    HIGH_DIM = 1024

    def __init__(self, num_classes=102, proj_dim=256):
        super().__init__()
        self.backbone = timm.create_model(
            'convnext_base',
            pretrained=True,
            features_only=True,
            out_indices=(2, 3)
        )
        self.low_level_norm = nn.LayerNorm(self.LOW_DIM)

        for name, module in _make_head(
                self.HIGH_DIM, self.LOW_DIM, num_classes, proj_dim).items():
            setattr(self, name, module)
        self.log_sigma_ce  = nn.Parameter(torch.zeros(1))
        self.log_sigma_aux = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        feats = self.backbone(x)   # [(B,512,H,W), (B,1024,H,W)]

        # Stage2 -> pool -> norm -> (B,512)
        feat_low_raw = self.low_level_norm(
            torch.flatten(F.adaptive_avg_pool2d(feats[0], (1, 1)), 1)
        )

        # Stage3 -> CBAM -> GeM -> (B,1024)
        l4            = self.ca(feats[1]) * feats[1]
        l4            = self.sa(l4) * l4
        feat_high_raw = torch.flatten(self.gem(l4), 1)

        return _forward_head(self, feat_low_raw, feat_high_raw)


# ---------------------------------------------------------------
# Factory
# ---------------------------------------------------------------

def get_model(num_classes=102, backbone="swin_b"):
    backbone = backbone.lower().strip()
    if backbone == "resnet50":
        return CBAM_ResNet50_Fusion(num_classes)
    elif backbone == "swin_b":
        return CBAM_SwinB_Fusion(num_classes)
    elif backbone == "convnext_b":
        return CBAM_ConvNeXtB_Fusion(num_classes)
    else:
        raise ValueError(
            f"Unknown backbone '{backbone}'. "
            "Choose: 'resnet50' | 'swin_b' | 'convnext_b'"
        )