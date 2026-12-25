"""Start Kit before importing simulator-dependent code. No Kit imports at module load."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback
THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party"
OMNIDRONES = THIRD_PARTY / "OmniDrones"
ASSETS = OMNIDRONES / "omni_drones" / "robots" / "assets" / "usd"
ORBIT_GEOMETRY = (THIRD_PARTY / "orbit" / "source" / "extensions" / "omni.isaac.orbit"
                  / "omni" / "isaac" / "orbit" / "terrains" / "height_field" / "utils.py")


def discover(name):
    try:
        return importlib.util.find_spec(name)
    except (ImportError, ValueError, AttributeError):
        return None


def backend():
    requested = os.environ.get("NAVRL_ISAAC", "auto")
    if requested not in ("auto", "5.1", "legacy"):
        raise ValueError("NAVRL_ISAAC must be auto, 5.1 or legacy")
    if requested == "auto":
        return "5.1" if discover("isaacsim") is not None else "legacy"
    return requested


def prepare_paths():
    if backend() == "5.1":
        # Only import the vendored controller, rotor and TorchRL helpers.
        # Never put third_party/warp, rl, tensordict or Orbit on sys.path.
        path = str(OMNIDRONES)
        if path not in sys.path:
            sys.path.insert(0, path)



def close_simulation(app):
    """close kit after reports and checkpoints have been written."""


    error=sys.exc_info()[1]
    if backend() == "5.1":
        if error is not None:
            traceback.print_exc()
            app.app.post_uncancellable_quit(130 if isinstance(error, KeyboardInterrupt) else 1)
        sys.stdout.flush()
        sys.stderr.flush()
        app.close()


def start_simulation(cfg):
    selected = backend()
    print(f"[NavRL] Isaac backend = {selected}, Python = {sys.executable}", flush=True)
    if cfg.viewer.get("record_video") is None:
        cfg.viewer.record_video = selected == "legacy" or not cfg.headless
    options = {"headless": bool(cfg.headless), "anti_aliasing": 1}
    if selected == "legacy":
        from omni.isaac.kit import SimulationApp
        options["extra_args"] = [
            "--/persistent/isaac/asset_root/default=http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/2023.1.0"
        ]
        return SimulationApp(options)

    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Isaac Sim 5.1.0 requires Python 3.11. Use its python.sh/python.bat or pip environment.")
    if cfg.device != cfg.sim.device or not str(cfg.device).startswith("cuda:"):
        raise ValueError("Set device and sim.device to the same CUDA device.")
    prepare_paths()
    from isaacsim import SimulationApp
    gpu = int(cfg.device.split(":")[1])

    app = SimulationApp(dict(options, active_gpu=gpu, physics_gpu=gpu, multi_gpu=False,
                             fast_shutdown=True))
    try:
        from isaacsim.core.version import get_version
        version = get_version()
        print(f"[NavRL] Isaac Sim version = {version[0]}", flush=True)
        if tuple(map(str, version[2:5])) != ("5", "1", "0"):
            raise RuntimeError(f"This backend targets Isaac Sim 5.1.0, found {version[0]}")
        import torch
        if not torch.cuda.is_available() or gpu >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {cfg.device} unavailable in {sys.executable}")
        torch.cuda.set_device(gpu)
        return app
    except BaseException:
        close_simulation(app)
        raise
