import numpy as np
import imgaug.augmenters as iaa
from typing import Any, Dict, List, Callable


def _convert_ranges(obj):
    if isinstance(obj, dict):
        return {k: _convert_ranges(v) for k, v in obj.items()}

    if isinstance(obj, list):
        # [a,b] -> (a,b)
        if (
            len(obj) == 2
            and all(isinstance(x, (int, float)) for x in obj)
        ):
            return (float(obj[0]), float(obj[1]))

        return [_convert_ranges(v) for v in obj]

    return obj


def _resolve_tta_callable(name: str) -> Callable[..., Any]:
    """Resolve an augmentation callable by its exact name.

    Resolution order:
    1) imgaug.augmenters (e.g. GaussianBlur, AdditiveGaussianNoise)
    2) this module globals (for custom local TTA functions)
    """
    if hasattr(iaa, name):
        aug = getattr(iaa, name)
        if callable(aug):
            return aug

    local_callable = globals().get(name)
    if callable(local_callable):
        return local_callable

    raise ValueError(
        f"Unknown TTA function '{name}'. Provide the exact callable name "
        "from imgaug.augmenters or a local function in tta.py."
    )


def _build_tta_sequence(tta_config: Dict[str, Any]) -> iaa.Sequential:
    if not isinstance(tta_config, dict):
        raise ValueError("tta_config must be a dictionary loaded from YAML/JSON.")

    pipeline = tta_config.get("pipeline", tta_config)
    random_order = bool(pipeline.get("random_order", True))
    augmentations = pipeline.get("augmentations", [])

    if not isinstance(augmentations, list) or not augmentations:
        raise ValueError("tta_config must include a non-empty 'augmentations' list.")

    augmenter_instances: List[Any] = []
    for aug_cfg in augmentations:
        if not isinstance(aug_cfg, dict):
            raise ValueError("Each augmentation entry must be a dictionary.")

        name = aug_cfg.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Each augmentation entry must include a non-empty 'name'.")

        params = aug_cfg.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ValueError(f"'params' for augmentation '{name}' must be a dictionary.")

        aug_callable = _resolve_tta_callable(name)
        params = _convert_ranges(params)
        augmenter_instances.append(aug_callable(**params))

    return iaa.Sequential(augmenter_instances, random_order=random_order)


def augmentation(img: np.ndarray, tta_config: Dict[str, Any] | None) -> np.ndarray:
    """Apply config-defined TTA augmentations.

    tta_config supports either:
    - {'pipeline': {'random_order': bool, 'augmentations': [{'name': str, 'params': dict}]}}
    - {'random_order': bool, 'augmentations': [...]} (pipeline at root)

    If no config is provided, the original image is returned unchanged.
    """
    if tta_config is None:
        # raise ValueError("tta_config is required for inference_mode='tta'.")
        return img

    augmentation_sequence = _build_tta_sequence(tta_config)
    augmented_img = augmentation_sequence(images=img)
    return augmented_img


def random_augmentation(img: np.ndarray, tta_config: Dict[str, Dict[str, Any]]) -> np.ndarray:
    seq = iaa.Sequential([
        # Small gaussian blur with random sigma between 0 and 0.5.
        iaa.GaussianBlur(sigma=(0.0, 0.5)),
        # Strengthen or weaken the contrast in each image.
        iaa.LinearContrast((0.75, 1.5)),
        # Add gaussian noise.
        # For 50% of all images, we sample the noise once per pixel.
        # For the other 50% of all images, we sample the noise per pixel AND
        # channel. This can change the color (not only brightness) of the
        # pixels.
        iaa.AdditiveGaussianNoise(scale=(0.0, 0.2*255), per_channel=True),
        # Make some images brighter and some darker.
        # In 100% of all cases, we sample the multiplier once per channel,
        # which can end up changing the color of the images.
        iaa.Multiply((0.8, 1.2), per_channel=1.0),
    ], random_order=False) # apply augmenters in random order

    augmented_img = seq(images=img)
    return augmented_img
