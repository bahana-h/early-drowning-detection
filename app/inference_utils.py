"""The three helpers the app needs from scripts/evaluate_detections.py, copied so the app does not import
the training/evaluation stack (datasets, loss, profiling). Keep in step with that script.

- load_weight:   load a trained checkpoint (strict)
- postprocess:   raw YOWO head outputs for one sample -> boxes, scores, labels (same as our evaluation)
- seq2d_forward: 2Dseq forward pass that also returns the ConvLSTM memory
- gt_boxes:      hand-labelled boxes of a Lifeguard clip frame (frames are 1-based)
"""
import os
import xml.etree.ElementTree as ET

import numpy as np
import torch

from utils.nms import nms  # repo code; the caller puts the repo on sys.path

import app_config as C

IMG = C.IMG


def load_weight(model, path):
    """utils.misc.load_weight without its import chain (which pulls in the dataset downloader).
    Strict: every layer must match the checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    return model


def postprocess(conf_l, cls_l, box_l, topk, score_min, nms_thr):
    """Same steps as YOWO.post_process_one_hot for ONE sample; returns a dict of numpy arrays."""
    rows = {k: [] for k in ("box", "score", "label", "obj", "p_swim", "p_drown", "level")}
    for level, (conf, cls, box) in enumerate(zip(conf_l, cls_l, box_l)):
        obj = conf.sigmoid()                     # [M,1]
        clsp = cls.sigmoid()                     # [M,C]
        scores = torch.sqrt(obj * clsp).flatten()
        k = min(topk, box.size(0))
        top_s, top_i = scores.sort(descending=True)
        top_s, top_i = top_s[:k], top_i[:k]
        keep = top_s > score_min
        top_s, top_i = top_s[keep], top_i[keep]
        anchor = torch.div(top_i, 2, rounding_mode="floor")
        rows["box"].append(box[anchor])
        rows["score"].append(top_s)
        rows["label"].append(top_i % 2)
        rows["obj"].append(obj[anchor, 0])
        rows["p_swim"].append(clsp[anchor, 0])
        rows["p_drown"].append(clsp[anchor, 1])
        rows["level"].append(torch.full_like(top_s, level))
    out = {k: torch.cat(v).float().cpu().numpy() for k, v in rows.items()}
    out["label"] = out["label"].astype(int)
    keep = np.zeros(len(out["score"]), bool)          # class-aware NMS
    for c in (0, 1):
        idx = np.where(out["label"] == c)[0]
        if len(idx):
            keep[idx[nms(out["box"][idx], out["score"][idx], nms_thr)]] = True
    out = {k: v[keep] for k, v in out.items()}
    out["box"] = np.round(np.clip(out["box"], 0, IMG))
    return out


def seq2d_forward(model, frame_seq, hidden):
    """YOWO_2Dseq forward (raw outputs) that also returns the ConvLSTM state, so a video can be run
    frame by frame with memory carried forward."""
    cls_seq, reg_seq = [], []
    for frame in frame_seq:
        c, r = model.backbone_2d(frame)
        cls_seq.append(c); reg_seq.append(r)
    new_h = [[None, None, None], [None, None, None]]
    for l in range(3):
        c3, new_h[0][l] = model.convlstm_cls[l](torch.stack([f[l] for f in cls_seq]), hidden[0][l])
        r3, new_h[1][l] = model.convlstm_reg[l](torch.stack([f[l] for f in reg_seq]), hidden[1][l])
        c4, r4 = c3[0].permute(1, 0, 2, 3, 4), r3[0].permute(1, 0, 2, 3, 4)
        for i in range(len(cls_seq)):
            cls_seq[i][l], reg_seq[i][l] = c4[i], r4[i]
    outs = []
    for cls_feats, reg_feats in zip(cls_seq, reg_seq):
        o = {"pred_conf": [], "pred_cls": [], "pred_box": [], "anchors": [], "strides": model.stride}
        for level, (cf, rf) in enumerate(zip(cls_feats, reg_feats)):
            cf, rf = model.heads[level](cf, rf)
            conf, cls, reg = model.conf_preds[level](rf), model.cls_preds[level](cf), model.reg_preds[level](rf)
            anchors = model.generate_anchors(conf.shape[-2:], model.stride[level])
            conf, cls, reg = [t.permute(0, 2, 3, 1).contiguous().flatten(1, 2) for t in (conf, cls, reg)]
            o["pred_conf"].append(conf); o["pred_cls"].append(cls)
            o["pred_box"].append(model.decode_boxes(anchors, reg, model.stride[level])); o["anchors"].append(anchors)
        outs.append(o)
    return outs, new_h


_xml_cache = {}
_LABELS = {"swim": 0, "drown": 1}


def gt_boxes(snippet, frame):
    """[[x1, y1, x2, y2, label], ...] for 1-based `frame` of `snippet`; label 0 = swim, 1 = drown."""
    if snippet not in _xml_cache:
        per = {}
        path = os.path.join(C.REPO, "dataset_lifeguard", "labels", f"{snippet}.xml")
        if os.path.exists(path):
            for img in ET.parse(path).getroot().iter("image"):
                per[int(img.get("id")) + 1] = [
                    [float(b.get("xtl")), float(b.get("ytl")), float(b.get("xbr")), float(b.get("ybr")),
                     _LABELS[b.get("label")]] for b in img.iter("box")]
        _xml_cache[snippet] = per
    return _xml_cache[snippet].get(frame, [])
