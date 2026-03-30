from datetime import datetime
from pathlib import Path

import shortuuid
from omegaconf import OmegaConf


def path_formatter(overrides, tag=""):

    path = f"{tag}__" if tag != "" else ""
    path += overrides

    path = (
        path.replace("[", "")
        .replace("]", "")
        .replace("}", "")
        .replace("{", "")
        .replace(")", "")
        .replace("(", "")
        .replace(",", "_")
        .replace("=", "_")
        .replace("/", ".")
        .replace("+", "")
        .replace("@", ".")
        .replace(" ", "")
    )
    if path == "":
        path = "baseline"
    return path


def uid():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    uid = shortuuid.ShortUUID().random(length=8)
    ts_uid = f"{ts}_{uid}"
    return ts_uid


def opt(path, default=None, _root_=None):
    return OmegaConf.select(_root_, path, default=default)


def project_root():
    return str(Path(__file__).parents[3].resolve())


def register_resolvers():
    OmegaConf.register_new_resolver("path_formatter", path_formatter, replace=True)
    OmegaConf.register_new_resolver("project_root", project_root, replace=True)
    OmegaConf.register_new_resolver("uid", uid, replace=True, use_cache=True)
    OmegaConf.register_new_resolver("opt", opt, replace=True)
