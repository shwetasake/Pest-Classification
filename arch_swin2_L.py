
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm


# ───────────────────────────────────────────────────────────────
# Shared building blocks (unchanged)
# ───────────────────────────────────────────────────────────────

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
    """DeWi-style projector for triplet loss space."""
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


# ───────────────────────────────────────────────────────────────
# NEW: MSFEProjector
# ───────────────────────────────────────────────────────────────

class MSFEProjector(nn.Module):
    """
    Multi-Scale Feature Extraction projector for the low-level branch.

    Takes a spatial feature map (B, C_in, H, W) and produces a
    single (B, out_dim) vector by:
      1. Running 4 parallel depthwise-separable CBS blocks with
         different kernel sizes (1x1, 3x3, 5x5, 7x7).
      2. Each branch: Conv(k) -> BN -> ReLU -> AdaptiveAvgPool(1,1)
      3. Concatenate all 4 pooled vectors -> Linear -> BN -> ReLU.

    Why depthwise-separable?
      At 14x14 spatial resolution a 7x7 full conv over 512 channels
      is expensive.  Depthwise-separable = depthwise(spatial) +
      pointwise(channel) cuts cost ~8x with almost no accuracy loss.

    out_dim matches the LOW_DIM used by the SE gate and aux_fc,
    so nothing else in the architecture needs to change.
    """
    def __init__(self, in_channels, out_dim, mid_channels=None):
        super().__init__()
        if mid_channels is None:
            mid_channels = max(out_dim // 4, 64)   # per-branch channels

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        def _dw_branch(k):
            """Depthwise-separable CBS: k×k depthwise + 1×1 pointwise."""
            pad = k // 2
            return nn.Sequential(
                # depthwise
                nn.Conv2d(in_channels, in_channels, k,
                          padding=pad, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                # pointwise
                nn.Conv2d(in_channels, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
            )

        self.branch1 = _dw_branch(1)   # 1×1: pure channel mixing
        self.branch3 = _dw_branch(3)   # 3×3: local texture
        self.branch5 = _dw_branch(5)   # 5×5: part-level detail
        self.branch7 = _dw_branch(7)   # 7×7: wider context

        # Fuse 4 branches
        fused = mid_channels * 4
        self.fuse = nn.Sequential(
            nn.Linear(fused, out_dim, bias=False),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # x: (B, C_in, H, W)
        b1 = torch.flatten(self.pool(self.branch1(x)), 1)   # (B, mid)
        b3 = torch.flatten(self.pool(self.branch3(x)), 1)
        b5 = torch.flatten(self.pool(self.branch5(x)), 1)
        b7 = torch.flatten(self.pool(self.branch7(x)), 1)
        return self.fuse(torch.cat([b1, b3, b5, b7], dim=1))  # (B, out_dim)


# ───────────────────────────────────────────────────────────────
# Shared head factory (unchanged names, MSFE replaces LayerNorm)
# ───────────────────────────────────────────────────────────────

def _make_head(high_dim, low_dim, num_classes, proj_dim):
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
    Shared forward logic.
    Returns: logits, aux_logits, proj_features, gate_entropy
    """
    # SE gate on low branch
    gate           = self.low_level_gate(feat_low_raw)
    feat_low_gated = feat_low_raw * gate
    aux_logits     = self.aux_fc(feat_low_gated)

    # Triplet projectors BEFORE dropout
    z_high        = self.proj_high(feat_high_raw)
    z_low         = self.proj_low(feat_low_gated)
    proj_features = torch.cat([z_high, z_low], dim=1)

    # Dropout for classifier path
    feat_high_d = self.dropout(feat_high_raw)
    feat_low_d  = self.dropout(feat_low_gated)

    # Attention-weighted fusion
    concat   = torch.cat([feat_high_d, feat_low_d], dim=1)
    weights  = self.fusion_gate(concat)            # (B, 2)

    # ── Gate entropy: H = -sum(w * log(w + eps))  ──────────────
    # Mean over batch, returned as a scalar for the caller to use.
    # High entropy = gate is balanced (good).
    # Low entropy  = gate is collapsed to one branch (bad).
    eps = 1e-8
    gate_entropy = -(weights * (weights + eps).log()).sum(dim=1).mean()

    combined = torch.cat([
        feat_high_d * weights[:, 0:1],
        feat_low_d  * weights[:, 1:2]
    ], dim=1)

    logits = self.fc(combined)
    return logits, aux_logits, proj_features, gate_entropy


# ───────────────────────────────────────────────────────────────
# Model 1: ResNet50
# ───────────────────────────────────────────────────────────────

class CBAM_ResNet50_Fusion(nn.Module):
    """
    ResNet50 backbone.
    Low branch: Layer3 (1024ch) -> MSFEProjector -> 512-dim
    High branch: Layer4 (2048ch) -> CBAM -> GeM -> 2048-dim
    Fused: 2560-dim
    """
    LOW_DIM  = 512
    HIGH_DIM = 2048

    def __init__(self, num_classes=102, proj_dim=256):
        super().__init__()
        resnet = models.resnet50(weights='ResNet50_Weights.IMAGENET1K_V1')
        self.initial_layers = nn.Sequential(*list(resnet.children())[:6])
        self.layer3         = resnet.layer3
        self.layer4         = resnet.layer4

        # NEW: replace 1×1 Conv projector with MSFEProjector
        self.low_level_projector = MSFEProjector(
            in_channels=1024, out_dim=self.LOW_DIM
        )

        for name, module in _make_head(
                self.HIGH_DIM, self.LOW_DIM, num_classes, proj_dim).items():
            setattr(self, name, module)
        self.log_sigma_ce  = nn.Parameter(torch.zeros(1))
        self.log_sigma_aux = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x            = self.initial_layers(x)
        l3           = self.layer3(x)
        # MSFEProjector takes spatial map directly
        feat_low_raw = self.low_level_projector(l3)          # (B, 512)
        l4           = self.layer4(l3)
        l4           = self.ca(l4) * l4
        l4           = self.sa(l4) * l4
        feat_high_raw = torch.flatten(self.gem(l4), 1)       # (B, 2048)
        return _forward_head(self, feat_low_raw, feat_high_raw)


# ───────────────────────────────────────────────────────────────
# Model 2: Swin-B
# ───────────────────────────────────────────────────────────────

class CBAM_Swin_Fusion(nn.Module):
    """
    Swin-B ImageNet-22K backbone only

    Low branch:
        Stage 3 -> 512 channels -> MSFEProjector

    High branch:
        Stage 4 -> 1024 channels -> CBAM -> GeM

    Final fused feature:
        512 + 1024 = 1536 dims
    """

    LOW_DIM  = 512
    HIGH_DIM = 1024

    def __init__(
        self,
        num_classes=102,
        proj_dim=256
    ):
        super().__init__()

        # ====================================================
        # SWIN-B IN22K BACKBONE
        # ====================================================

        self.backbone = timm.create_model(
            "swin_base_patch4_window7_224_in22k",
            pretrained=True,
            features_only=True,
            out_indices=(2, 3),
            dynamic_img_size=True,
        )

        # ====================================================
        # LOW LEVEL BRANCH
        # ====================================================

        self.low_level_projector = MSFEProjector(
            in_channels=self.LOW_DIM,
            out_dim=self.LOW_DIM
        )

        # ====================================================
        # HEAD
        # ====================================================

        for name, module in _make_head(
            self.HIGH_DIM,
            self.LOW_DIM,
            num_classes,
            proj_dim
        ).items():

            setattr(self, name, module)

        # ====================================================
        # ADAPTIVE UNCERTAINTY
        # ====================================================

        self.log_sigma_ce = nn.Parameter(
            torch.zeros(1)
        )

        self.log_sigma_aux = nn.Parameter(
            torch.zeros(1)
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(self, x):

        # feats:
        # Stage3 -> (B,H,W,512)
        # Stage4 -> (B,H,W,1024)

        feats = self.backbone(x)

        # ====================================================
        # LOW BRANCH
        # ====================================================

        l3_spatial = feats[0].permute(
            0, 3, 1, 2
        ).contiguous()

        feat_low_raw = self.low_level_projector(
            l3_spatial
        )

        # ====================================================
        # HIGH BRANCH
        # ====================================================

        l4_spatial = feats[1].permute(
            0, 3, 1, 2
        ).contiguous()

        # Channel Attention
        l4_spatial = (
            self.ca(l4_spatial) * l4_spatial
        )

        # Spatial Attention
        l4_spatial = (
            self.sa(l4_spatial) * l4_spatial
        )

        # GeM Pooling
        feat_high_raw = torch.flatten(
            self.gem(l4_spatial),
            1
        )

        # ====================================================
        # FINAL HEAD
        # ====================================================

        return _forward_head(
            self,
            feat_low_raw,
            feat_high_raw
        )
# ───────────────────────────────────────────────────────────────
# Model 3: ConvNeXt-Base
# ───────────────────────────────────────────────────────────────

class CBAM_ConvNeXtB_Fusion(nn.Module):
    """
    ConvNeXt-B backbone.
    Low branch: Stage2 (512ch) -> MSFEProjector -> 512-dim
    High branch: Stage3 (1024ch) -> CBAM -> GeM -> 1024-dim
    Fused: 1536-dim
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

        # NEW: MSFEProjector on Stage2 (512ch, H×W)
        self.low_level_projector = MSFEProjector(
            in_channels=self.LOW_DIM, out_dim=self.LOW_DIM
        )

        for name, module in _make_head(
                self.HIGH_DIM, self.LOW_DIM, num_classes, proj_dim).items():
            setattr(self, name, module)
        self.log_sigma_ce  = nn.Parameter(torch.zeros(1))
        self.log_sigma_aux = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        feats = self.backbone(x)   # [(B,512,H,W), (B,1024,H,W)]

        # Stage2 -> MSFEProjector -> (B,512)
        feat_low_raw = self.low_level_projector(feats[0])

        # Stage3 -> CBAM -> GeM -> (B,1024)
        l4            = self.ca(feats[1]) * feats[1]
        l4            = self.sa(l4) * l4
        feat_high_raw = torch.flatten(self.gem(l4), 1)

        return _forward_head(self, feat_low_raw, feat_high_raw)


# ───────────────────────────────────────────────────────────────
# Factory
# ───────────────────────────────────────────────────────────────

def get_model(num_classes=102, backbone="swin_b_in22k"):
    backbone = backbone.lower().strip()
    if backbone == "resnet50":
        return CBAM_ResNet50_Fusion(num_classes)
    elif backbone == "swin_b_in22k":                    # add this
        return CBAM_Swin_Fusion(num_classes)
    elif backbone == "convnext_b":
        return CBAM_ConvNeXtB_Fusion(num_classes)
    else:
        raise ValueError(
            f"Unknown backbone '{backbone}'. "
            "Choose: 'resnet50' | 'swin_b_in22k' | 'convnext_b'"
        )