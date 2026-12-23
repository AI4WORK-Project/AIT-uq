import random
import cv2
import numpy as np
from functools import partial
from typing import Dict, List, Any, Callable


def setup_tta_functions(tta_config: Dict[str, Dict[str, Any]]) -> List[Callable[[Any], np.ndarray]]:

    TTA_REGISTRY = {
        "random_brightness": random_brightness,
        "random_noise": random_noise
    }
    
    tta_functions = []

    for name, params in tta_config.items():
        if name not in TTA_REGISTRY:
            raise ValueError(f"Unknown TTA: {name}")
        
        func = partial(TTA_REGISTRY[name], **params)
        tta_functions.append(func)

    return tta_functions


# select random tta function
def random_augmentation(img: np.ndarray, tta_config: Dict[str, Dict[str, Any]]) -> np.ndarray:
    # tta_functions = [random_brightness, random_noise]
    tta_functions = setup_tta_functions(tta_config)
    # tta_func = random.choice(tta_functions)
    # augmented_img = tta_func(img=img)

    augmented_img = img.copy()
    for tta_func in tta_functions:
        # print(f"Available TTA: {tta_func.func.__name__} with params {tta_func.keywords}")
        augmented_img = tta_func(img=augmented_img)
    
    return augmented_img


def random_brightness(img: np.ndarray = None, brightness_jitter: float = 0.1) -> np.ndarray:
    alpha = random.uniform(1.0 - brightness_jitter, 1.0 + brightness_jitter) # brightness jitter of +/-brightness_jitter*100%
    brightened_img = cv2.convertScaleAbs(img, alpha=alpha, beta=0)
    return brightened_img


def random_noise(img: np.ndarray = None, mean: float = 0.0, std: float = 0.0, pixel_percentage: float = 1.0) -> np.ndarray:
    noise = np.random.normal(mean, std, img.shape).astype(np.int16)
    mask = np.random.rand(img.shape[0], img.shape[1]) < pixel_percentage
    mask = mask[..., None]  # expand dimensions for broadcasting
    noise = noise * mask.astype(np.int16)
    noisy_img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy_img
