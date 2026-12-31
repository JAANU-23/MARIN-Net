from .CBDNet import CBDNet
from .speclite_cbdnet import SpecWaveCBDNet
from .marin_net_v2 import MARINNetV2
from .baselines import UNet, DLinkNet34, DeepLabV3ResNet34


def build_model(arch: str, **kwargs):
    """Factory creating any baseline, CBDNet variant, SpecWave-CBDNet, or MARIN-Net v2 model."""
    registry = {
        "cbdnet": CBDNet,
        "speclite": SpecWaveCBDNet,
        "specwave_cbdnet": SpecWaveCBDNet,
        "marin_net_v2": MARINNetV2,
        "marin_v2": MARINNetV2,
        "unet": UNet,
        "dlinknet34": DLinkNet34,
        "deeplabv3_r34": DeepLabV3ResNet34,
    }
    key = arch.lower()
    if key not in registry:
        raise ValueError(f"Unknown arch '{arch}'. Available: {sorted(registry.keys())}")
    return registry[key](**kwargs)


__all__ = [
    "CBDNet",
    "SpecWaveCBDNet",
    "MARINNetV2",
    "UNet",
    "DLinkNet34",
    "DeepLabV3ResNet34",
    "build_model",
]
