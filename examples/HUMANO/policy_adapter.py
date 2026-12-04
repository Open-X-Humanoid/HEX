"""Adapt a fine-tuned HEX checkpoint to HUMANO's HTTP policy interface."""

from pathlib import Path
import os

import numpy as np
from PIL import Image


STATE_PARTS = (
    ("left_leg", 6), ("right_leg", 6), ("waist", 3),
    ("left_arm", 7), ("left_hand", 7), ("right_arm", 7), ("right_hand", 7),
    ("root_orientation", 4), ("projected_gravity", 3),
)
EMBODIMENT_TAG = "unitree_g1_sonic"
ACTION_HORIZON = 40
ACTION_DIM = 78


def pack_state(state):
    parts = []
    for name, size in STATE_PARTS:
        if name not in state:
            raise ValueError(
                f"Missing state.{name}; use the updated HUMANO policy/sonic_policy.py"
            )
        value = np.asarray(state[name], dtype=np.float32)
        if value.shape != (size,) or not np.isfinite(value).all():
            raise ValueError(f"state.{name} must be finite with shape ({size},)")
        parts.append(value)
    return np.concatenate(parts)


def normalize_state(state, statistics):
    lower = np.asarray(statistics["q01"], dtype=np.float32)
    upper = np.asarray(statistics["q99"], dtype=np.float32)
    if lower.shape != (50,) or upper.shape != (50,):
        raise ValueError("Expected 50-D HUMANO state statistics")
    normalized = state.copy()
    active = lower != upper
    normalized[active] = 2 * (state[active] - lower[active]) / (upper[active] - lower[active]) - 1
    return np.clip(normalized, -1, 1).reshape(1, 1, 50)


def unnormalize_actions(actions, statistics):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 3 or actions.shape[0] != 1 or actions.shape[1] < ACTION_HORIZON:
        raise ValueError(f"Expected HEX actions [1, T >= 40, D], got {actions.shape}")
    if actions.shape[2] < ACTION_DIM:
        raise ValueError(f"Expected at least 78 action dimensions, got {actions.shape}")
    lower = np.asarray(statistics["q01"], dtype=np.float32)
    upper = np.asarray(statistics["q99"], dtype=np.float32)
    if lower.shape != (ACTION_DIM,) or upper.shape != (ACTION_DIM,):
        raise ValueError("Expected 78-D HUMANO action statistics")
    result = (actions[0, :ACTION_HORIZON, :ACTION_DIM] + 1) / 2 * (upper - lower) + lower
    if not np.isfinite(result).all():
        raise ValueError("Predicted actions contain NaN or infinity")
    return result.astype(np.float32)


class HexPolicy:
    def __init__(self, checkpoint):
        import torch

        from hex.model.framework.base_framework import baseframework

        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        for filename in ("config.yaml", "dataset_statistics.json", "embodiment_registry.json"):
            artifact = checkpoint.parent.parent / filename
            if not artifact.is_file():
                raise FileNotFoundError(f"Missing training artifact: {artifact}")
        self.model = baseframework.from_pretrained(str(checkpoint))
        self.model = self.model.to(os.environ.get("HEX_DEVICE", "cuda")).eval()
        self.statistics = self.model.norm_stats[EMBODIMENT_TAG]
        registry = self.model.state_registry[EMBODIMENT_TAG]
        if registry.get("others") != {"start": 43, "end": 50, "dim": 7}:
            raise ValueError("Checkpoint must register root_orientation/gravity as others[43:50]")
        if self.model.action_registry[EMBODIMENT_TAG] != ACTION_DIM:
            raise ValueError("Checkpoint must predict 78-D SONIC/hand actions")
        self.reset()

    def reset(self):
        self.model.reset()
        self._inference_seed = None

    def predict(self, observation):
        import torch

        state = normalize_state(pack_state(observation["state"]), self.statistics["state"])
        image = np.asarray(observation["image"]["ego_view"])
        if image.shape != (360, 640, 3) or image.dtype != np.uint8:
            raise ValueError("image.ego_view must be an RGB uint8 array with shape (360, 640, 3)")
        seed = observation.get("inference_seed")
        if seed is not None and seed != self._inference_seed:
            torch.manual_seed(int(seed))
            self._inference_seed = seed
        with torch.inference_mode():
            prediction = self.model.predict_action(
                batch_images=[[Image.fromarray(image).resize((224, 224))]],
                instructions=[observation["instruction"]],
                state=state,
                tags=[EMBODIMENT_TAG],
            )
        return unnormalize_actions(prediction["normalized_actions"], self.statistics["action"])


def load_policy(checkpoint):
    return HexPolicy(checkpoint)
