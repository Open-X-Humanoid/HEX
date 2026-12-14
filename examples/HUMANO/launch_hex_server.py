"""Expose the HEX policy through HUMANO launch_evaluation.py's server CLI."""

import argparse
import logging
import os
from pathlib import Path
import random
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("remote",), default="remote")
    parser.add_argument("--run-dir", required=True, help="HEX checkpoint .pt file")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=22085)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    checkpoint = Path(args.run_dir).expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"--run-dir must point to a HEX checkpoint file: {checkpoint}")

    hex_root = Path(__file__).resolve().parents[2]
    humano_root = hex_root.parent / "HUMANO"
    if not (humano_root / "src/humano").is_dir():
        humano_root = hex_root.parent / "code/HUMANO"
    humano_root = Path(os.environ.get("HUMANO_ROOT", humano_root))
    model_root = hex_root / "pretrained_models"
    if not model_root.is_dir() and (hex_root / "pretrain_models").is_dir():
        model_root = hex_root / "pretrain_models"
    model_root = Path(os.environ.get("HEX_MODEL_ROOT", model_root))
    sys.path[:0] = [str(hex_root), str(hex_root / "examples/HUMANO"), str(humano_root / "src")]
    os.environ["HEX_DEVICE"] = args.device
    os.environ.setdefault("HEX_BASE_VLM", str(model_root / "Qwen3-VL-2B-Instruct"))
    os.environ.setdefault("HEX_ATTN_IMPLEMENTATION", "sdpa")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

    if args.seed is not None:
        import numpy as np
        import torch

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    from humano.policy.server import serve
    from policy_adapter import load_policy

    logging.basicConfig(level=logging.INFO)
    serve(load_policy(str(checkpoint)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
