import importlib
import os
from typing import Any, Optional

from yacs.config import CfgNode as CN

_C = CN()

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def resolve_repo_path(path: str) -> str:
    """Resolves a relative path against the working directory, falling back to the repository root.

    Lets config entries such as './weights/...' or 'src/config/...' work when run from outside the repository.
    """
    if os.path.isabs(path) or os.path.exists(path):
        return path
    repo_path = os.path.join(REPO_ROOT, path)
    return repo_path if os.path.exists(repo_path) else path


def get_cfg(config_file: Optional[str] = None, new_allowed: bool = True) -> CN:
    cfg = _C.clone()
    cfg.set_new_allowed(new_allowed)
    if config_file:
        cfg.merge_from_file(config_file)
    return cfg


def merge_cfg(cfg_1: CN, cfg_2: CN) -> CN:
    cfg_1 = cfg_1.clone()
    cfg_1.merge_from_other_cfg(cfg_2)
    return cfg_1


def find_config_path(filename: str) -> str:
    """Tries to find the config file in ., src/config, or the same locations under the repository root.

    Args:
        filename: Config file name or path.

    Returns:
        Absolute path to config.
    """
    if os.path.isfile(filename):
        return filename
    # Try in src/config/, then relative to the repository root
    for try_path in (
        os.path.join("src", "config", filename),
        os.path.join(REPO_ROOT, filename),
        os.path.join(REPO_ROOT, "src", "config", filename),
    ):
        if os.path.isfile(try_path):
            return try_path
    raise FileNotFoundError(f"Could not find config file: {filename}")


def import_class_from_path(path: str) -> Any:
    module = importlib.import_module(".".join(path.split(".")[:-1]))
    return getattr(module, path.split(".")[-1])
