"""Run inside the uv environment that already contains Isaac Sim 5.1.0."""
from importlib import metadata
import importlib.util
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "training" / "scripts"


def install():
    if sys.version_info[:2] != (3, 11) or importlib.util.find_spec("isaacsim") is None:
        raise SystemExit("Use the Python 3.11 executable from the uv environment containing Isaac Sim 5.1.0.")
    if sys.prefix == sys.base_prefix or not shutil.which("uv"):
        raise SystemExit("Use the existing Isaac Sim virtual environment and make uv available on PATH.")
    version = metadata.version("isaacsim")
    if version.split(".")[:3] != ["5", "1", "0"]:
        raise SystemExit(f"Expected isaacsim 5.1.0 in {sys.executable}, found {version}.")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(f"CUDA unavailable in {sys.executable} (torch {torch.__version__}). Check the Sim environment first.")
    print(f"Installing NavRL into {sys.prefix} (Isaac Sim {version}, torch {torch.__version__})", flush=True)
    # uv venv need not contain pip. Do not sync/prune the user's project, or
    # replace the CUDA stack when resolving TorchRL's generic torch dependency.
    uv = ["uv", "pip", "install", "--python", sys.executable]
    with tempfile.TemporaryDirectory() as scratch:
        constraints = Path(scratch) / "isaac-constraints.txt"
        frozen = []
        for name in ("numpy", "protobuf", "click", "psutil", "pydantic", "packaging", "pillow", "requests"):
            try:
                frozen.append(f"{name}=={metadata.version(name)}")
            except metadata.PackageNotFoundError:
                pass
        constraints.write_text("\n".join(frozen) + "\n", encoding="utf-8")
        subprocess.run([*uv, "-c", str(constraints), "-r", str(ROOT / "requirements-isaac51.txt")], check=True)
    subprocess.run([*uv, "--no-deps", "tensordict==0.6.2", "torchrl==0.6.0"], check=True)


def main():
    commands = {"check": "smoke_actor", "smoke": "smoke_actor", "trial": "train",
                "train": "train", "eval": "eval"}
    if len(sys.argv) < 2 or sys.argv[1] not in (*commands, "install"):
        raise SystemExit("Usage: navrl51.py {install|check|smoke|trial|train|eval} [Hydra overrides]")
    action, args = sys.argv[1], sys.argv[2:]
    if action in ("install", "check") and args:
        raise SystemExit(f"{action} takes no additional arguments")
    if action == "install":
        install()
        return
    os.environ["NAVRL_ISAAC"] = "5.1"
    sys.path.insert(0, str(SCRIPTS))
    if action == "check":
        args = ["--preflight"]
    elif action in ("trial", "train", "eval"):
        defaults = {"headless": "true", "wandb.mode": "offline"}
        if action == "trial":
            defaults.update({"env.num_envs": "2", "max_frame_num": "1024",
                             "env.max_episode_length": "96", "viewer.record_video": "false"})
        overridden = {arg.partition("=")[0] for arg in args}
        args += [f"{key}={value}" for key, value in defaults.items() if key not in overridden]
    script = str(SCRIPTS / (commands[action] + ".py"))
    sys.argv = [script, *args]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
