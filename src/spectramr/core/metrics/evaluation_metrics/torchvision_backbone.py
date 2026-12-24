"""The single guarded torchvision import shared by the Inception-based metrics."""

try:
    import torchvision
    from torchvision.models import Inception_V3_Weights, inception_v3
except ImportError:
    torchvision = None


if torchvision is None:
    inception_v3 = Inception_V3_Weights = None

__all__ = ["Inception_V3_Weights", "inception_v3", "torchvision"]
