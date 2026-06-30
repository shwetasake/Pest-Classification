"""
optim.py — Layer-wise Learning Rate Decay (UPDATED)

Supports:
------------------------------------------------------
✓ ResNet50
✓ Swin-B ImageNet-22K
✓ Swin-L ImageNet-22K
✓ ConvNeXt-B

Features:
------------------------------------------------------
✓ Backbone-specific LR decay
✓ Higher LR for new fusion layers
✓ No weight decay for uncertainty parameters
✓ Compatible with your 5-fold script
"""

import torch.optim as optim


def get_llrd_optimizer(
    model,
    base_lr=1e-4,
    decay_rate=0.85,
    backbone="swin_b_in22k"
):

    backbone = backbone.lower().strip()

    # =========================================================
    # NEWLY ADDED MODULES
    # =========================================================

    new_lr = base_lr * 3.0

    new_params = [

        # low-level gating
        {
            'params': model.low_level_gate.parameters(),
            'lr': new_lr,
            'name': 'low_level_gate'
        },

        # auxiliary classifier
        {
            'params': model.aux_fc.parameters(),
            'lr': new_lr,
            'name': 'aux_fc'
        },

        # CBAM
        {
            'params': model.ca.parameters(),
            'lr': new_lr,
            'name': 'channel_attention'
        },

        {
            'params': model.sa.parameters(),
            'lr': new_lr,
            'name': 'spatial_attention'
        },

        # GeM pooling
        {
            'params': model.gem.parameters(),
            'lr': new_lr,
            'name': 'gem_pool'
        },

        # fusion gate
        {
            'params': model.fusion_gate.parameters(),
            'lr': new_lr,
            'name': 'fusion_gate'
        },

        # final classifier
        {
            'params': model.fc.parameters(),
            'lr': new_lr,
            'name': 'classifier'
        },

        # projection heads
        {
            'params': model.proj_high.parameters(),
            'lr': new_lr,
            'name': 'proj_high'
        },

        {
            'params': model.proj_low.parameters(),
            'lr': new_lr,
            'name': 'proj_low'
        },

        # uncertainty weighting parameters
        {
            'params': [model.log_sigma_ce,
                       model.log_sigma_aux],

            'lr': base_lr,

            'weight_decay': 0.0,

            'name': 'log_sigma'
        },
    ]

    # =========================================================
    # RESNET50
    # =========================================================

    if backbone == "resnet50":

        backbone_params = [

            {
                'params': model.initial_layers.parameters(),
                'lr': base_lr * (decay_rate ** 3),
                'name': 'initial_layers'
            },

            {
                'params': model.layer3.parameters(),
                'lr': base_lr * (decay_rate ** 2),
                'name': 'layer3'
            },

            {
                'params': model.layer4.parameters(),
                'lr': base_lr * decay_rate,
                'name': 'layer4'
            },

            {
                'params': model.low_level_projector.parameters(),
                'lr': new_lr,
                'name': 'low_level_projector'
            },
        ]

    # =========================================================
    # SWIN-B IN22K
    # =========================================================

    elif backbone == "swin_b_in22k":

        backbone_params = [

            # pretrained backbone
            {
                'params': model.backbone.parameters(),

                'lr': base_lr * decay_rate,

                'name': 'swinb_in22k_backbone'
            },

            # low-level projector
            {
                'params': model.low_level_projector.parameters(),

                'lr': new_lr,

                'name': 'low_level_projector'
            },
        ]

    # =========================================================
    # SWIN-L
    # =========================================================

    elif backbone == "swin_l":

        backbone_params = [

            {
                'params': model.backbone.parameters(),

                'lr': base_lr * decay_rate,

                'name': 'swinl_backbone'
            },

            {
                'params': model.low_level_projector.parameters(),

                'lr': new_lr,

                'name': 'low_level_projector'
            },
        ]

    # =========================================================
    # CONVNEXT
    # =========================================================

    elif backbone == "convnext_b":

        backbone_params = [

            {
                'params': model.backbone.parameters(),

                'lr': base_lr * decay_rate,

                'name': 'convnext_backbone'
            },

            {
                'params': model.low_level_projector.parameters(),

                'lr': new_lr,

                'name': 'low_level_projector'
            },
        ]

    # =========================================================
    # ERROR
    # =========================================================

    else:
        raise ValueError(
            f"Unknown backbone: {backbone}"
        )

    # =========================================================
    # OPTIMIZER
    # =========================================================

    optimizer = optim.AdamW(

        backbone_params + new_params,

        weight_decay=5e-3,

        betas=(0.9, 0.999)
    )

    return optimizer