"""File helpers: pickles (optionally gzipped), JSON, the parameters of a checkpoint."""
import gzip
import json
import os
import pickle

import torch


def load_pkl(filename):
    """Load .pkl / .pickle / .pt, optionally gzipped (.gz); None for other extensions."""
    name, ext = os.path.splitext(filename)
    opener = open
    if ext == ".gz":
        name, ext = os.path.splitext(name)
        opener = gzip.open
    if ext not in (".pkl", ".pickle", ".pt"):
        return None
    with opener(filename, "rb") as f:
        return pickle.load(f)


def load_json(filename):
    with open(filename, "r") as f:
        return json.load(f)


def load_state_dict(ckpt_path, use_ema: bool = True) -> dict:
    """The parameters of the model of a Lightning checkpoint (Pomelo/scripts/train.py; the EMA weights if use_ema and present), on the CPU, without the
    "model." / "_orig_mod." prefixes"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    params = ckpt["ema"]["weights"] if use_ema and "ema" in ckpt else ckpt["state_dict"]
    params = {k[len("model."):]: v for k, v in params.items() if k.startswith("model.")}
    return {k.replace("_orig_mod.", ""): v for k, v in params.items()}
