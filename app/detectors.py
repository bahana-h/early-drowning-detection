"""Detectors behind one interface:  detector.predict(frames) -> list[Box].

`frames` is the list of every frame seen so far (224x224 RGB uint8 numpy arrays, 30 fps); each detector
takes what it needs from it. Boxes are in 224x224 pixel coordinates.
"""
import argparse
import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

import app_config as C


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    label: int      # 0 = swimming, 1 = drowning
    score: float


def pick_device():
    """Apple GPU (MPS) or CUDA when present, else CPU. Set DROWNING_DEVICE=cpu (or cuda/mps) to choose."""
    import torch
    if os.environ.get("DROWNING_DEVICE"):
        return torch.device(os.environ["DROWNING_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _repo_imports():
    """Import the repo's model code and our inference helpers (the repo expects its root as cwd)."""
    import torch
    torch.serialization.add_safe_globals([argparse.Namespace])
    if C.REPO not in sys.path:
        sys.path.insert(0, C.REPO)
    cwd = os.getcwd()
    os.chdir(C.REPO)
    try:
        from config import build_default_config, build_model_config  # repo config package
        from models import build_model
        import inference_utils as E
        load_weight = E.load_weight
    finally:
        os.chdir(cwd)
    return build_default_config, build_model_config, build_model, load_weight, E


def _to_boxes(d):
    return [Box(*map(float, d["box"][i]), int(d["label"][i]), float(d["score"][i])) for i in range(len(d["score"]))]


class Detector:
    """Base class. `step` = run a prediction every `step` frames; `min_frames` = frames needed first."""
    step = 6
    min_frames = 1
    live = True

    def predict(self, frames):
        raise NotImplementedError

    def reset(self):
        pass


class YowoDetector(Detector):
    """YOWOv2-tiny (supervised or semi-supervised fine-tuned). Input: 32 frames spaced 6 apart
    (the newest frame and about 6.2 s of history). Missing history is padded with the first frame,
    as in training."""

    def __init__(self, config_name, checkpoint, device=None):
        import torch
        bdc, bmc, build_model, load_weight, E = _repo_imports()
        args = SimpleNamespace(config=config_name, fold=3, weight=None, cuda=None)
        cwd = os.getcwd(); os.chdir(C.REPO)
        try:
            self.cfg, mcfg = bdc(args), bmc(args)
            self.device = device or pick_device()
            model, _ = build_model(args, self.cfg, mcfg, self.device, num_classes=2, trainable=False)
            model = load_weight(model, checkpoint).to(self.device).eval()
        finally:
            os.chdir(cwd)
        model.trainable = True  # raw outputs; post-processing below matches our evaluation script
        self.model, self.E, self.torch = model, E, torch
        self.T, self.dist = self.cfg["T_len"], self.cfg["T_distance"]
        self.step = self.dist

    def predict(self, frames):
        torch = self.torch
        n = len(frames)
        idx = [max(0, n - 1 - k * self.dist) for k in range(self.T)][::-1]
        clip = np.stack([frames[i] for i in idx])                       # [T, H, W, 3] uint8
        x = torch.from_numpy(clip).float().permute(3, 0, 1, 2)[None]    # [1, 3, T, H, W], 0-255 like the repo
        with torch.no_grad():
            out = self.model(x.to(self.device))
        d = self.E.postprocess([c[0] for c in out["pred_conf"]], [c[0] for c in out["pred_cls"]],
                               [c[0] for c in out["pred_box"]], self.cfg["topk"], 0.05, self.cfg["nms_thresh"])
        return _to_boxes(d)


class Seq2DDetector(Detector):
    """2Dseq-tiny: one frame every 3, with ConvLSTM memory carried from frame to frame."""

    def __init__(self, config_name, checkpoint, device=None):
        bdc, bmc, build_model, load_weight, E = _repo_imports()
        import torch
        args = SimpleNamespace(config=config_name, fold=3, weight=None, cuda=None)
        cwd = os.getcwd(); os.chdir(C.REPO)
        try:
            self.cfg, mcfg = bdc(args), bmc(args)
            self.device = device or pick_device()
            model, _ = build_model(args, self.cfg, mcfg, self.device, num_classes=2, trainable=False)
            model = load_weight(model, checkpoint).to(self.device).eval()
        finally:
            os.chdir(cwd)
        model.trainable = True
        self.model, self.E, self.torch = model, E, torch
        self.step = self.cfg["S_distance"]
        self.reset()

    def reset(self):
        self.hidden = [[None] * 3, [None] * 3]

    def predict(self, frames):
        torch = self.torch
        x = torch.from_numpy(frames[-1]).float().permute(2, 0, 1)[None, None]   # [S=1, B=1, 3, H, W]
        with torch.no_grad():
            outs, self.hidden = self.E.seq2d_forward(self.model, x.to(self.device), self.hidden)
        o = outs[0]
        d = self.E.postprocess([c[0] for c in o["pred_conf"]], [c[0] for c in o["pred_cls"]],
                               [c[0] for c in o["pred_box"]], self.cfg["topk"], 0.05, self.cfg["nms_thresh"])
        return _to_boxes(d)


class ReplayDetector(Detector):
    """Saved detections for the 10 test clips (methods that need the offline multi-stage pipeline).
    predict() returns the saved boxes for the current frame, if that frame was scored."""
    live = False
    step = 1

    def __init__(self, file, variant, snippet):
        d = pd.read_csv(file)
        if variant is not None and "variant" in d:
            d = d[d.variant == variant]
        d = d[(d.split == "test") & (d.snippet == snippet) & (d.score >= 0.05)]
        self.by_frame = {k: g for k, g in d.groupby("keyframe")}
        self.n = 0

    def reset(self):
        self.n = 0

    def predict(self, frames):
        self.n += 1                                 # called once per frame; keyframes are 1-based
        g = self.by_frame.get(self.n)
        if g is None:
            return None                             # this frame was not scored
        return [Box(r.x1, r.y1, r.x2, r.y2, int(r.label), float(r.score)) for r in g.itertuples()]


def make_detector(name, snippet=None):
    if name in C.LIVE_MODELS:
        m = C.LIVE_MODELS[name]
        cls = YowoDetector if m["kind"] == "yowo" else Seq2DDetector
        return cls(m["config"], m["checkpoint"])
    m = C.REPLAY_MODELS[name]
    if snippet is None:
        raise ValueError("This method only has saved results for the example test clips.")
    return ReplayDetector(m["file"], m["variant"], snippet)
