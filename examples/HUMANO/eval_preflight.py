"""Check shared evaluation requirements before starting any simulation workers."""

import argparse
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen


def main() -> None:
    default_host, default_port, *extra = sys.argv[1:]
    if "--help" in extra:
        return
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=int(default_port))
    parser.add_argument("--sim-mode", default="mujoco_isaac")
    args, _ = parser.parse_known_args(extra)

    if "isaac" in args.sim_mode:
        accepted = os.environ.get("OMNI_KIT_ACCEPT_EULA", "").lower() in {"y", "yes", "1"}
        spec = importlib.util.find_spec("isaacsim")
        if spec is None or spec.origin is None:
            raise SystemExit("Isaac Sim is not installed in the selected HUMANO Python environment.")
        package = Path(spec.origin).resolve().parent
        for marker in (package.parent / "omni" / "EULA_ACCEPTED", package / "kit" / "EULA_ACCEPTED"):
            if marker.is_file():
                accepted = accepted or marker.read_text().strip().lower() in {"y", "yes", "1"}
        if not accepted:
            raise SystemExit(
                "Isaac Sim requires acceptance of the NVIDIA Omniverse License Agreement:\n"
                "https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html\n"
                "After reviewing and accepting it, run: OMNI_KIT_ACCEPT_EULA=YES bash "
                "scripts/humano/eval_suite.sh (or eval_task.sh)."
            )
        # R595 crashes in RTX SceneDb initialization even with an empty stage.
        # Check the host driver before spawning a suite of failing workers.
        try:
            driver_query = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SystemExit(f"Cannot query the NVIDIA driver: {exc}") from exc
        if driver_query.returncode:
            raise SystemExit(f"NVIDIA driver query failed: {driver_query.stderr.strip()}")
        drivers = set(driver_query.stdout.split())
        isaac_version = version("isaacsim")
        if isaac_version.startswith(("4.5.", "5.0.", "5.1.")) and any(
            driver.startswith("595.") for driver in drivers
        ):
            raise SystemExit(
                f"The installed Isaac Sim {isaac_version} runtime crashes during RTX rendering "
                f"with NVIDIA driver {', '.join(sorted(drivers))} "
                "(librtx.scenedb.plugin.so).\n"
                "For this pinned runtime, use a compatible R580 HOST driver. To keep R595, "
                "migrate HUMANO to a newer Isaac Sim runtime supporting R595 in a separate "
                "environment; simply bypassing this check does not fix rendering.\n"
                "NVIDIA confirmation: https://forums.developer.nvidia.com/t/371957/3"
            )

    url = f"http://{args.host}:{args.port}/health"
    try:
        with urlopen(url, timeout=10) as response:
            health = json.load(response)
    except (OSError, URLError, ValueError) as exc:
        raise SystemExit(
            f"Policy server is unavailable at {url}: {exc}\n"
            "Set HOST and PORT to the running model service before starting evaluation."
        ) from exc
    if not isinstance(health, dict) or health.get("status") != "ok":
        raise SystemExit(f"Policy server is not ready at {url}: {health!r}")
    if health.get("action_shape") != [40, 78]:
        raise SystemExit(f"Expected dex3 action shape [40, 78] at {url}, got {health.get('action_shape')!r}.")
    print(f"[Preflight] Policy ready at {url}; action_shape=[40, 78].", flush=True)


if __name__ == "__main__":
    main()
