"""ResNet builder: feature extraction (freeze base) or fine-tuning (unfreeze some)."""
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights, ResNet34_Weights, ResNet50_Weights

from .config import NUM_CLASSES, RESNET_VARIANT


WEIGHT_MAP = {
    "resnet18": (models.resnet18, ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, ResNet50_Weights.IMAGENET1K_V1),
}


def build_resnet(num_classes=NUM_CLASSES, variant=None, pretrained=True):
    variant = variant or RESNET_VARIANT
    fn, weights = WEIGHT_MAP[variant]
    model = fn(weights=weights if pretrained else None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_resnet_from_scratch(num_classes=NUM_CLASSES, variant=None):
    """Same architecture as build_resnet but no pre-trained weights (random init)."""
    return build_resnet(num_classes=num_classes, variant=variant, pretrained=False)


def set_feature_extraction(model):
    """Freeze all parameters except the final classifier (fc)."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    return model


def set_fine_tuning(model, unfreeze_from="layer4"):
    """
    Unfreeze from given layer onward. Options: 'layer4', 'layer3'.
    Always train fc.
    """
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    if unfreeze_from == "layer4":
        for p in model.layer4.parameters():
            p.requires_grad = True
    elif unfreeze_from == "layer3":
        for p in model.layer3.parameters():
            p.requires_grad = True
        for p in model.layer4.parameters():
            p.requires_grad = True
    return model


def get_model(mode="feature_extraction", num_classes=NUM_CLASSES, variant=None):
    """mode: 'feature_extraction', 'fine_tuning', or 'from_scratch'."""
    if mode == "from_scratch":
        model = build_resnet_from_scratch(num_classes=num_classes, variant=variant)
        return model
    model = build_resnet(num_classes=num_classes, variant=variant)
    if mode == "feature_extraction":
        set_feature_extraction(model)
    else:
        set_fine_tuning(model, unfreeze_from="layer4")
    return model


def load_checkpoint(model, checkpoint_path, device=None):
    """Load model state from a saved checkpoint (e.g. feature_extraction_best.pt)."""
    ckpt = torch.load(checkpoint_path, map_location=device or "cpu", weights_only=True)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    if device is not None:
        model.to(device)
    return model
