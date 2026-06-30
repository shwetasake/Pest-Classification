# """
# optim.py — Layer-wise Learning Rate Decay optimizer

# Supports all three backbones via get_llrd_optimizer(model, backbone=...).

# ResNet50:
#   initial_layers -> layer3 -> layer4 -> new components
#   Decay:  0.85^3  -> 0.85^2 -> 0.85^1 -> 3x base_lr

# Swin-B / ConvNeXt-B:
#   Full backbone gets base_lr * 0.85 (single decay level — timm models
#   have internal stage handling, applying per-stage decay manually
#   risks missing layers and causing silent zero-gradient bugs)
#   New components get 3x base_lr as before

# All models:
#   weight_decay = 5e-3
#   log_sigma scalars: base_lr, weight_decay=0.0
# """

# import torch.optim as optim


# def get_llrd_optimizer(model, base_lr=1e-4, decay_rate=0.85, backbone="resnet50"):
#     """
#     Args:
#         model      : model instance (any of the three architectures)
#         base_lr    : LR for new (random-init) components
#         decay_rate : multiplicative decay for pretrained backbone layers
#         backbone   : "resnet50" | "swin_b" | "convnext_b"

#     Returns:
#         AdamW optimizer
#     """
#     new_lr  = base_lr * 3.0
#     backbone = backbone.lower().strip()

#     # ── Shared new-component param groups (same for all backbones) ────────
#     new_component_params = [
#         {'params': model.low_level_gate.parameters(),
#          'lr': new_lr, 'name': 'low_level_gate'},
#         {'params': model.aux_fc.parameters(),
#          'lr': new_lr, 'name': 'aux_fc'},
#         {'params': model.ca.parameters(),
#          'lr': new_lr, 'name': 'channel_attention'},
#         {'params': model.sa.parameters(),
#          'lr': new_lr, 'name': 'spatial_attention'},
#         {'params': model.gem.parameters(),
#          'lr': new_lr, 'name': 'gem_pooling'},
#         {'params': model.fusion_gate.parameters(),
#          'lr': new_lr, 'name': 'fusion_gate'},
#         {'params': model.fc.parameters(),
#          'lr': new_lr, 'name': 'fc_head'},
#         {'params': model.proj_high.parameters(),
#          'lr': new_lr, 'name': 'proj_high'},
#         {'params': model.proj_low.parameters(),
#          'lr': new_lr, 'name': 'proj_low'},
#         {
#             'params':       [model.log_sigma_ce, model.log_sigma_aux],
#             'lr':            base_lr,
#             'weight_decay':  0.0,
#             'name':          'log_sigma'
#         },
#     ]

#     if backbone == "resnet50":
#         # Fine-grained LLRD: four stage groups
#         backbone_params = [
#             {
#                 'params': model.initial_layers.parameters(),
#                 'lr':     base_lr * (decay_rate ** 3),
#                 'name':   'initial_layers'
#             },
#             {
#                 'params': model.layer3.parameters(),
#                 'lr':     base_lr * (decay_rate ** 2),
#                 'name':   'layer3'
#             },
#             {
#                 'params': model.layer4.parameters(),
#                 'lr':     base_lr * decay_rate,
#                 'name':   'layer4'
#             },
#             # 1x1 projector is new (random init) — gets new_lr
#             {
#                 'params': model.low_level_projector.parameters(),
#                 'lr':     new_lr,
#                 'name':   'low_level_projector'
#             },
#         ]

#     elif backbone in ("swin_b", "convnext_b"):
#         # Single backbone group — timm handles internal stage structure
#         # Using a single group avoids accidentally missing parameters
#         backbone_params = [
#             {
#                 'params': model.backbone.parameters(),
#                 'lr':     base_lr * decay_rate,
#                 'name':   'backbone'
#             },
#         ]
#         # Both swin and convnext have their own normalisation layers
#         # for the low-level branch
#         if backbone == "swin_b":
#             new_component_params.append({
#                 'params': model.low_level_bn.parameters(),
#                 'lr':     new_lr,
#                 'name':   'low_level_bn'
#             })
#         else:
#             new_component_params.append({
#                 'params': model.low_level_pool.parameters(),
#                 'lr':     new_lr,
#                 'name':   'low_level_pool'
#             })

#     else:
#         raise ValueError(f"Unknown backbone: {backbone}")

#     params = backbone_params + new_component_params
#     return optim.AdamW(params, weight_decay=5e-3)





"""
optim.py — Layer-wise Learning Rate Decay

ResNet50: four-stage LLRD
Swin-B / ConvNeXt-B: single backbone group (avoids missing params from timm internals)
All new components: 3x base_lr
log_sigma scalars: base_lr, no weight decay
"""

import torch.optim as optim


def get_llrd_optimizer(model, base_lr=1e-4, decay_rate=0.85, backbone="swin_b"):
    new_lr  = base_lr * 3.0
    backbone = backbone.lower().strip()

    # Shared new-component groups (same for all backbones)
    new_params = [
        {'params': model.low_level_gate.parameters(),  'lr': new_lr, 'name': 'low_level_gate'},
        {'params': model.aux_fc.parameters(),          'lr': new_lr, 'name': 'aux_fc'},
        {'params': model.ca.parameters(),              'lr': new_lr, 'name': 'ca'},
        {'params': model.sa.parameters(),              'lr': new_lr, 'name': 'sa'},
        {'params': model.gem.parameters(),             'lr': new_lr, 'name': 'gem'},
        {'params': model.fusion_gate.parameters(),     'lr': new_lr, 'name': 'fusion_gate'},
        {'params': model.fc.parameters(),              'lr': new_lr, 'name': 'fc'},
        {'params': model.proj_high.parameters(),       'lr': new_lr, 'name': 'proj_high'},
        {'params': model.proj_low.parameters(),        'lr': new_lr, 'name': 'proj_low'},
        {'params': model.fpn.parameters(), 'lr': new_lr, 'name': 'fpn'},
        {
            'params':       [model.log_sigma_ce, model.log_sigma_aux],
            'lr':            base_lr,
            'weight_decay':  0.0,
            'name':          'log_sigma'
        },
    ]

    if backbone == "resnet50":
        backbone_params = [
            {'params': model.initial_layers.parameters(),
             'lr': base_lr * (decay_rate ** 3), 'name': 'initial_layers'},
            {'params': model.layer3.parameters(),
             'lr': base_lr * (decay_rate ** 2), 'name': 'layer3'},
            {'params': model.layer4.parameters(),
             'lr': base_lr * decay_rate,         'name': 'layer4'},
            {'params': model.low_level_projector.parameters(),
             'lr': new_lr, 'name': 'low_level_projector'},
        ]

    # for main_swin1.py
    # elif backbone == "swin_b":
    #     backbone_params = [
    #         {'params': model.backbone.parameters(),
    #          'lr': base_lr * decay_rate, 'name': 'swin_backbone'},
    #         {'params': model.low_level_bn.parameters(),
    #          'lr': new_lr, 'name': 'low_level_bn'},
    #     ]

    #for main_swin2.py
    elif backbone == "swin_b":
        backbone_params = [
            {'params': model.backbone.parameters(),
            'lr': base_lr * decay_rate, 'name': 'swin_backbone'},
            {'params': model.low_level_projector.parameters(),
            'lr': new_lr, 'name': 'low_level_projector'},
        ]

    # for main_conv1.py
    # elif backbone == "convnext_b":
    #     backbone_params = [
    #         {'params': model.backbone.parameters(),
    #          'lr': base_lr * decay_rate, 'name': 'convnext_backbone'},
    #         {'params': model.low_level_norm.parameters(),
    #          'lr': new_lr, 'name': 'low_level_norm'},
    #     ]

    #for main_con2.py
    elif backbone == "convnext_b":
        backbone_params = [
            {'params': model.backbone.parameters(),
            'lr': base_lr * decay_rate, 'name': 'convnext_backbone'},
            {'params': model.low_level_projector.parameters(),
            'lr': new_lr, 'name': 'low_level_projector'},
        ]

    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    return optim.AdamW(backbone_params + new_params, weight_decay=5e-3)