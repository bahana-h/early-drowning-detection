"""Drowning detection: research prototype.

Run from the project root:
    PYTORCH_ENABLE_MPS_FALLBACK=1 .env/bin/streamlit run app/streamlit_app.py
"""
import collections
import glob
import io
import math
import os
import sys
import tempfile
import time
import wave

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app_config as C  # noqa: E402
import detectors as D  # noqa: E402
from alarm import AlarmTracker, iou  # noqa: E402

st.set_page_config(page_title="Drowning detection prototype", layout="wide")
DISCLAIMER = "Research prototype. Not a substitute for lifeguards or certified safety equipment."
DISPLAY = 448  # displayed size of the analysed square
REPORT = os.path.join(C.RESULTS, "report")

# colours: cyan/blue = normal, amber = building towards an alarm, red = drowning / alarm
HEX = dict(swim="#38BDF8", drown="#EF4444", watch="#F59E0B", clear="#10B981", muted="#94A3B8",
           border="#1E3A5F", model_b="#F472B6")
SWIM_RGB, DROWN_RGB, WHITE = (56, 189, 248), (239, 68, 68), (255, 255, 255)

st.markdown(f"""<style>
[data-testid="stSidebar"] {{ min-width: 370px; }}
[data-testid="stMetricValue"] {{ font-family: 'IBM Plex Mono', ui-monospace, monospace;
                                 font-variant-numeric: tabular-nums; }}
[data-testid="stMetric"] {{ border-color: {HEX['border']} !important; }}
[data-testid="stImageCaption"], [data-testid="stCaptionContainer"] {{ font-variant-numeric: tabular-nums; }}
[data-testid="stImageCaption"] {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: .8rem; }}
[data-testid="stAudio"] {{ display: none; }}
.quiet {{ border: 1px solid {HEX['border']}; color: {HEX['muted']}; padding: .35rem .7rem; border-radius: 4px;
          font-size: .82rem; margin-bottom: 1rem; }}
.alert {{ border: 1px solid {HEX['drown']}; border-left-width: 4px; color: #FCA5A5; padding: .5rem .8rem;
          border-radius: 4px; font-size: .92rem; margin-bottom: .6rem; font-variant-numeric: tabular-nums; }}
.alert b {{ color: {HEX['drown']}; text-transform: uppercase; letter-spacing: .04em; margin-right: .3rem; }}
.pill {{ display: inline-flex; align-items: center; gap: .45rem; padding: .25rem .7rem; border-radius: 4px;
         font-weight: 600; font-size: .88rem; border: 1px solid; margin: .1rem 0 .5rem 0; letter-spacing: .03em;
         font-variant-numeric: tabular-nums; }}
.pill .dot {{ width: .6rem; height: .6rem; border-radius: 50%; background: currentColor; }}
.pill.clear {{ color: {HEX['clear']}; border-color: {HEX['clear']}66; background: {HEX['clear']}1a; }}
.pill.watch {{ color: {HEX['watch']}; border-color: {HEX['watch']}66; background: {HEX['watch']}1a; }}
.pill.alarm {{ color: {HEX['drown']}; border-color: {HEX['drown']}; background: {HEX['drown']}26;
 }}
.pill.idle  {{ color: {HEX['muted']}; border-color: {HEX['muted']}55; background: transparent; }}
.pill .sub  {{ font-weight: 400; opacity: .85; }}
.legend {{ font-size: .82rem; color: {HEX['muted']}; display: flex; gap: 1.1rem; flex-wrap: wrap; margin: .2rem 0 .8rem 0; }}
.legend .k {{ display: inline-block; width: 16px; height: 11px; margin-right: 5px; vertical-align: -1px;
              border: 2px solid; border-radius: 2px; }}
.subtitle {{ color: {HEX['muted']}; margin-top: -0.6rem; margin-bottom: .8rem; font-family: 'IBM Plex Mono', monospace; font-size: .85rem; }}
.modelhead {{ font-weight: 600; margin-bottom: .2rem; }}
.ttable {{ width: 100%; border-collapse: collapse; font-size: .86rem; margin: .3rem 0 1rem 0; }}
.ttable th {{ text-align: left; font-weight: 600; color: {HEX['muted']}; font-size: .78rem; text-transform: uppercase;
  letter-spacing: .04em; padding: .45rem .6rem; border-bottom: 1px solid {HEX['border']}; }}
.ttable td {{ padding: .55rem .6rem; border-bottom: 1px solid {HEX['border']}; vertical-align: top; line-height: 1.4; }}
.ttable td:first-child {{ font-weight: 600; width: 17%; }}
.ttable td:last-child {{ font-family: 'IBM Plex Mono', monospace; white-space: nowrap; }}
</style>""", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------------------
# models offered (short display names → internal model names in app_config)
# --------------------------------------------------------------------------------------------------
APPROACHES = {
    "YOWOv2 — supervised": ("live", lambda p: "YOWOv2-tiny (supervised, all labels)"),
    "2Dseq — supervised": ("live", lambda p: "2Dseq-tiny (supervised, all labels)"),
    "Semi: YOWO fine-tuned": (
        "live", lambda p: f"Semi-supervised: YOWO fine-tuned, {p}% of drowning clips labelled"),
    "Semi: Video+Pose (frozen)": (
        "replay", lambda p: f"Semi-supervised: frozen video+pose features + classifier, {p}% labelled"),
    "Semi: anomaly net fine-tuned": (
        "replay", lambda p: f"Semi-supervised: anomaly network fine-tuned, {p}% labelled"),
    "Anomaly — no drowning labels": (
        "replay", lambda p: "Anomaly detection: pose + video, no drowning labels (best label-free method)"),
}
SEMI = [k for k in APPROACHES if k.startswith("Semi")]
CURVE_NAME = {"Semi: YOWO fine-tuned": "YOWO fine-tuned", "Semi: Video+Pose (frozen)": "Frozen video+pose + classifier",
              "Semi: anomaly net fine-tuned": "Anomaly network fine-tuned"}
SOURCES = ["Example from our dataset", "Upload a video"]

# What each test clip shows (from the frames, and YOWOv2's drowning AP on that video)
CLIP_NOTES = {
    "ofWuFIb_Luw": "clear catch",
    "zglBOktOoJY": "clear catch, several people",
    "lcB1184hw30": "hard case: blurry, under water",
    "Y_nXru9bjbA": "false-alarm test",
    "wNs90x6b8OI": "false-alarm test, close-up",
    "wQdAEA4a8IA": "small and far away",
    "OsmCQeJndVM": "child with a float",
    "5YHUlEP7auA": "next to a ring float",
    "H35eyL2M-ng": "near a lane rope",
    "82PyW_G61MU": "heavy splashing",
}
DEMO_CLIP = 3  # ofWuFIb_Luw


@st.cache_data
def csv(name):
    return pd.read_csv(os.path.join(REPORT, name))


@st.cache_data
def test_scores():
    """Drown AP on the 10 test clips for each model name, shown next to the selector."""
    out = {}
    try:
        a = csv("anomaly.csv").set_index("method")
        out["YOWOv2-tiny (supervised, all labels)"] = a.loc["YOWOv2-tiny", "AP50_drown"]
        out["2Dseq-tiny (supervised, all labels)"] = a.loc["2Dseq-tiny", "AP50_drown"]
        out[APPROACHES["Anomaly — no drowning labels"][1](0)] = a.loc["#4 Pose (A + B + C + P)", "AP50_drown"]
        inv = {v: k for k, v in CURVE_NAME.items()}
        for r in csv("fewlabel_curve.csv").itertuples():
            if r.method in inv:
                out[APPROACHES[inv[r.method]][1](int(r.pct))] = r.drown_AP_seed0
    except Exception:
        pass
    return out


@st.cache_data
def video_ap():
    try:
        pv = csv("per_video.csv")
        return dict(zip(pv[pv.model == "YOWOv2-tiny"].video, pv[pv.model == "YOWOv2-tiny"].AP50_drown))
    except Exception:
        return {}


@st.cache_resource(show_spinner="Loading model…")
def live_detector(name):
    return D.make_detector(name)


@st.cache_data
def gallery():
    rows = [l.strip().split(",") for l in open(C.TEST_LIST) if l.strip()]
    return [(s, k == "d") for s, k in rows if os.path.isdir(os.path.join(C.FRAMES_DIR, s))]


def clip_frames(snippet):
    return sorted(glob.glob(os.path.join(C.FRAMES_DIR, snippet, "*.jpg")))


@st.cache_resource
def gt_lookup():
    return D._repo_imports()[4].gt_boxes


@st.cache_data
def gt_timeline(snippet):
    """(start_s, end_s) intervals where some person is hand-labelled drowning."""
    fn, n = gt_lookup(), len(clip_frames(snippet))
    out, start = [], None
    for f in range(1, n + 2):
        d = f <= n and any(int(g[4]) == 1 for g in fn(snippet, f))
        t = (f - 1) / C.DATASET_FPS
        if d and start is None:
            start = t
        elif not d and start is not None:
            out.append((start, t)); start = None
    return out


def beep(pad=0):
    """A short alarm tone. `pad` adds that many silent samples so each alarm's audio element is unique."""
    sr, t = 22050, np.arange(int(22050 * 0.6) + pad) / 22050
    tone = (0.4 * np.sin(2 * math.pi * 880 * t) * (np.sin(2 * math.pi * 4 * t) > 0)).astype(np.float32)
    if pad:
        tone[-pad:] = 0
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((tone * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


_uid = [0]


def uid(prefix):
    """A fresh key for elements that are redrawn many times in one run."""
    _uid[0] += 1
    return f"{prefix}_{_uid[0]}"


def fmt_t(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


# --------------------------------------------------------------------------------------------------
# video sources: 30 frames per second, square crop
# --------------------------------------------------------------------------------------------------
def crop_rect(h, w, cx, cy, size):
    s = int(min(h, w) * size)
    x = int(np.clip(cx * w - s / 2, 0, w - s)); y = int(np.clip(cy * h - s / 2, 0, h - s))
    return x, y, s


def square_crop(img, cx, cy, size):
    x, y, s = crop_rect(*img.shape[:2], cx, cy, size)
    return img[y:y + s, x:x + s]


def resample(frames_with_time):
    """Turn (time_s, frame) at any rate into a 30 fps stream (drop or repeat frames)."""
    emitted = 0
    for t, f in frames_with_time:
        target = int(t * C.DATASET_FPS) + 1
        while emitted < target:
            emitted += 1
            yield f


def file_source(path, crop):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or C.DATASET_FPS

    def gen():
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield i / fps, square_crop(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), *crop)
            i += 1
        cap.release()
    return resample(gen())


def gallery_source(snippet):
    for f in clip_frames(snippet):
        yield np.array(Image.open(f).convert("RGB"))


def upload_info(upload):
    """First frame and length of an uploaded video (read once, then kept in this session only)."""
    key = ("upload_info", upload.file_id)
    if key not in st.session_state:
        tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(upload.name)[1], delete=False)
        try:
            tmp.write(upload.getbuffer()); tmp.close()
            cap = cv2.VideoCapture(tmp.name)
            ok, f = cap.read()
            fps = cap.get(cv2.CAP_PROP_FPS) or C.DATASET_FPS
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            cap.release()
        finally:
            os.remove(tmp.name)
        st.session_state[key] = (cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if ok else None, n / fps if n else None)
    return st.session_state[key]


# --------------------------------------------------------------------------------------------------
# boxes, drawing and checking against the hand labels
# --------------------------------------------------------------------------------------------------
def shown_boxes(boxes, thr):
    """Boxes above the threshold; where a swim and a drown box cover the same person, keep the higher."""
    keep = []
    for b in sorted([b for b in boxes if b.score >= thr], key=lambda b: -b.score):
        if all(iou((b.x1, b.y1, b.x2, b.y2), (k.x1, k.y1, k.x2, k.y2)) < 0.5 for k in keep):
            keep.append(b)
    return keep


def check(boxes, gt):
    """Compare shown boxes with hand labels (IoU >= 0.5). Returns table rows and counts."""
    rows, tp, fp = [], 0, 0
    for b in boxes:
        bb = (b.x1, b.y1, b.x2, b.y2)
        best = max(gt, key=lambda g: iou(bb, g[:4]), default=None)
        lab = "drowning" if b.label == 1 else "swimming"
        if best is None or iou(bb, best[:4]) < 0.5:
            truth, ok = "no labelled person", False
        else:
            truth = "drowning" if int(best[4]) == 1 else "swimming"
            ok = truth == lab
        if b.label == 1:
            tp, fp = tp + ok, fp + (not ok)
        rows.append({"Model says": lab, "Confidence": round(b.score, 2), "Hand label": truth,
                     "Result": "correct" if ok else "wrong"})
    drown_gt = [g for g in gt if int(g[4]) == 1]
    found = sum(any(b.label == 1 and iou((b.x1, b.y1, b.x2, b.y2), g[:4]) >= 0.5 for b in boxes) for g in drown_gt)
    for g in drown_gt:
        if not any(b.label == 1 and iou((b.x1, b.y1, b.x2, b.y2), g[:4]) >= 0.5 for b in boxes):
            rows.append({"Model says": "—", "Confidence": None, "Hand label": "drowning", "Result": "missed"})
    return rows, tp, fp, len(drown_gt) - found


PILL_CSS = {"correct": f"color:{HEX['clear']};background-color:{HEX['clear']}22;font-weight:600",
            "wrong": f"color:{HEX['drown']};background-color:{HEX['drown']}22;font-weight:600",
            "missed": f"color:{HEX['watch']};background-color:{HEX['watch']}22;font-weight:600"}


def table_view(rows):
    if not rows:
        return pd.DataFrame({"Model says": ["nobody detected"]})
    df = pd.DataFrame(rows)
    df["Confidence"] = df["Confidence"].map(lambda v: "" if v is None or pd.isna(v) else f"{v:.2f}")
    sty = df.style
    if "Result" in df:
        sty = sty.map(lambda v: PILL_CSS.get(v, ""), subset=["Result"])
    return sty.map(lambda v: f"color:{HEX['drown']}" if v == "drowning" else
                   (f"color:{HEX['swim']}" if v == "swimming" else ""), subset=["Model says"])


def dashed_rect(img, p1, p2, col, dash=4, gap=4):
    for k in range(p1[0], p2[0], dash + gap):
        cv2.line(img, (k, p1[1]), (min(k + dash, p2[0]), p1[1]), col, 1)
        cv2.line(img, (k, p2[1]), (min(k + dash, p2[0]), p2[1]), col, 1)
    for k in range(p1[1], p2[1], dash + gap):
        cv2.line(img, (p1[0], k), (p1[0], min(k + dash, p2[1])), col, 1)
        cv2.line(img, (p2[0], k), (p2[0], min(k + dash, p2[1])), col, 1)


def bracket_rect(img, p1, p2, col):
    """Camera-feed style box: a faint full outline with bold corner brackets."""
    (x1, y1), (x2, y2) = p1, p2
    over = img.copy()
    cv2.rectangle(over, p1, p2, col, 1)
    cv2.addWeighted(over, 0.45, img, 0.55, 0, img)
    L = max(6, int(0.28 * min(x2 - x1, y2 - y1)))
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * L, cy), col, 3, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * L), col, 3, cv2.LINE_AA)


def draw(frame224, boxes, gt=None):
    img = cv2.resize(frame224, (DISPLAY, DISPLAY), interpolation=cv2.INTER_LINEAR)
    s = DISPLAY / C.IMG
    for x1, y1, x2, y2, lab in (gt or []):
        dashed_rect(img, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), WHITE)
    for b in boxes:
        col = DROWN_RGB if b.label == 1 else SWIM_RGB
        p1, p2 = (int(b.x1 * s), int(b.y1 * s)), (int(b.x2 * s), int(b.y2 * s))
        bracket_rect(img, p1, p2, col)
        txt = f"{'DROWNING' if b.label == 1 else 'swimming'} {b.score:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 6, p1[1] - 3)
        cv2.rectangle(img, (p1[0], ty - th - 5), (p1[0] + tw + 6, ty + 1), col, -1)
        cv2.putText(img, txt, (p1[0] + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)
    return img


def pill_html(state, detail=""):
    title = {"clear": "CLEAR", "watch": "WATCH", "alarm": "ALARM", "idle": "READY", "warm": "WARMING UP"}[state]
    css = "idle" if state in ("idle", "warm") else state
    return f'<div class="pill {css}"><span class="dot"></span>{title}<span class="sub">— {detail}</span></div>'


def alarm_state(tracker, t, dur):
    """clear / watch / alarm from the alarm tracker right after an update at time t."""
    if not tracker.tracks:
        return "clear", "no one called drowning"
    if any(tr.alarmed for tr in tracker.tracks):
        return "alarm", f"possible drowning (called drowning for ≥ {dur:.1f} s)"
    streak = max(t - tr.start for tr in tracker.tracks)
    return "watch", f"drowning signal for {streak:.1f} s of {dur:.1f} s"


LEGEND = (f'<div class="legend"><span><span class="k" style="border-color:{HEX["drown"]}"></span>Red = drowning prediction'
          f'</span><span><span class="k" style="border-color:{HEX["swim"]}"></span>Blue = swimming prediction</span>'
          '<span><span class="k" style="border-color:#fff;border-style:dashed;border-width:1px"></span>'
          'Dashed white = hand label</span><span>Number = model confidence (0–1)</span></div>')


# --------------------------------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------------------------------
def preset(compare):
    ss = st.session_state
    ss.update(source=SOURCES[0], clip=DEMO_CLIP, approach_0="YOWOv2 — supervised", compare=compare,
              show_gt=True, thr=0.5, dur=2.0, show_swim=True)
    if compare:
        ss.update(approach_1="Semi: YOWO fine-tuned", pct_1=20)


def sparkline(approach, pct):
    cd = csv("fewlabel_curve.csv")
    cd = cd[cd.method == CURVE_NAME[approach]][["pct", "drown_AP_seed0"]].rename(columns={"drown_AP_seed0": "ap"})
    x = alt.X("pct:Q", scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(values=C.SEMI_PCTS, title=None, labelFontSize=9,
                                                                          format="d", grid=False))
    y = alt.Y("ap:Q", scale=alt.Scale(domain=[0, 70]), axis=alt.Axis(values=[0, 30, 60], title=None, labelFontSize=9))
    line = alt.Chart(cd).mark_line(color=HEX["swim"], strokeWidth=2, point=alt.OverlayMarkDef(size=18,
                                                                                               color=HEX["swim"])).encode(
        x=x, y=y, tooltip=[alt.Tooltip("pct:Q", title="% labelled"), alt.Tooltip("ap:Q", title="drowning AP (%)")])
    here = alt.Chart(cd[cd.pct == pct]).mark_point(size=110, filled=True, color=HEX["watch"],
                                                   stroke="#0B1622", strokeWidth=2).encode(x=x, y=y)
    ref = alt.Chart(pd.DataFrame({"ap": [64.8]})).mark_rule(strokeDash=[3, 3], color=HEX["muted"]).encode(y="ap:Q")
    reft = alt.Chart(pd.DataFrame({"ap": [64.8], "t": ["all labels, YOWOv2: 64.8"]})).mark_text(
        align="left", dx=2, dy=-5, fontSize=9, color=HEX["muted"]).encode(y="ap:Q", x=alt.value(2), text="t")
    st.altair_chart((ref + reft + line + here).properties(height=105), width="stretch")
    st.caption("Drowning AP vs. share of drowning clips labelled. Dot: current setting.")


def model_picker(i, offered, default):
    key = f"approach_{i}"
    if st.session_state.get(key) not in offered:
        st.session_state[key] = default
    approach = st.selectbox("Approach" if i == 0 else "Second approach", offered, key=key,
                            help="Full names: YOWOv2-tiny and 2Dseq-tiny are trained with every label. "
                                 "'Semi' methods see only some labelled drowning clips. 'Anomaly' sees no drowning "
                                 "labels at all.")
    st.session_state.setdefault(f"pct_{i}", 50)
    pct = (st.select_slider("Drowning clips labelled in training (%)", C.SEMI_PCTS, key=f"pct_{i}")
           if approach in SEMI else 100)
    name = APPROACHES[approach][1](pct)
    score = test_scores().get(name)
    if score is not None:
        ref = "" if approach.startswith("YOWOv2") else (
            f" <span style='color:{HEX['muted']}'>(fully supervised YOWOv2: 64.8%)</span>")
        st.markdown(f"Drowning AP@0.5 on the 10 test clips: **{score:.1f}%**" + ref,
                    unsafe_allow_html=True)
        st.caption("How well drowning swimmers are found and boxed, penalised for false boxes. Higher is better.")
    if approach in SEMI:
        sparkline(approach, pct)
    if APPROACHES[approach][0] == "replay":
        st.caption("Replays detections saved from the offline evaluation (scored every 6th frame from frame 187).")
    return dict(approach=approach, pct=pct, name=name, live=APPROACHES[approach][0] == "live",
                short=approach + (f", {pct}%" if approach in SEMI else ""))


with st.sidebar:
    p1, p2 = st.columns(2)
    p1.button("Demo preset", on_click=preset, args=(False,), width="stretch",
              help="Test clip 4 (a clear catch) with YOWOv2 and the hand labels shown")
    p2.button("Compare preset", on_click=preset, args=(True,), width="stretch",
              help="Same clip: YOWOv2 with all labels vs YOWO fine-tuned with 20% of drowning clips labelled")

    st.header("Video")
    source = st.radio("Source", SOURCES, key="source")
    snippet, upload, crop, clip_len = None, None, (0.5, 0.5, 1.0), None
    if source == SOURCES[0]:
        g = gallery()
        labels = [f"Test clip {i + 1}: {'drowning' if d else 'swimming only'} — {CLIP_NOTES.get(s[:11], '')}"
                  for i, (s, d) in enumerate(g)]
        if "clip" not in st.session_state:
            st.session_state.clip = min(DEMO_CLIP, len(g) - 1)
        k = st.selectbox("Example clip", range(len(g)), format_func=lambda i: labels[i], key="clip")
        snippet = g[k][0]
        clip_len = len(clip_frames(snippet)) / C.DATASET_FPS
        ap = video_ap().get(snippet[:11])
        st.caption(f"Video {snippet[:11]} · {fmt_t(clip_len)}"
                   + (f" · YOWOv2 drowning AP {ap:.0f}%" if ap is not None else "")
                   + ". Test clip: unseen in training, hand-labelled.")
    else:
        upload = st.file_uploader("Pool video", type=["mp4", "mov", "avi", "m4v"])
        st.subheader("Area to analyse")
        st.caption("The models were trained on close-up square crops of a pool (people roughly 20–60 px tall "
                   "in a 224×224 crop). Choose a square around the area to watch.")
        cx = st.slider("Centre, left → right (%)", 0, 100, 50) / 100
        cy = st.slider("Centre, top → bottom (%)", 0, 100, 50) / 100
        size = st.slider("Square size (% of the shorter side)", 10, 100, 100) / 100
        crop = (cx, cy, size)
        if upload is not None:
            first, clip_len = upload_info(upload)
            if first is not None:
                prev = first.copy()
                x, y, s = crop_rect(*prev.shape[:2], *crop)
                lw = max(2, prev.shape[1] // 200)
                shade = prev.copy(); shade[:] = (prev * 0.35).astype(np.uint8)
                shade[y:y + s, x:x + s] = prev[y:y + s, x:x + s]
                cv2.rectangle(shade, (x, y), (x + s, y + s), SWIM_RGB, lw)
                st.image(shade, caption="Original frame. Only the bright square is analysed; it is resized to "
                                        "224×224 (shown on the right of the main page).", width="stretch")

    st.header("Model")
    offered = [a for a, (kind, _) in APPROACHES.items() if kind == "live" or snippet]
    if snippet is None:
        st.caption("Anomaly detection and two semi-supervised methods need an offline multi-stage pipeline, "
                   "so their saved results are only available for the example clips.")
    sels = [model_picker(0, offered, offered[0])]
    st.session_state.setdefault("compare", False)
    compare = st.toggle("Compare two models side by side", key="compare")
    if compare:
        sels.append(model_picker(1, offered, "Semi: YOWO fine-tuned"))
        if sels[1]["name"] == sels[0]["name"]:
            st.warning("Both sides use the same model; pick a different approach or percentage.")
        st.caption("Both models run on every frame; playback may be slower than real time.")

    with st.expander("Advanced settings"):
        for k, v in dict(thr=0.5, dur=2.0, show_swim=True, show_gt=True).items():
            st.session_state.setdefault(k, v)
        thr = st.slider("Confidence threshold", 0.05, 0.95, step=0.05, key="thr",
                        help="Boxes below this confidence are hidden and never count towards an alarm.")
        dur = st.slider("Alarm when drowning lasts (seconds)", 0.0, 6.0, step=0.2, key="dur")
        show_swim = st.checkbox("Show swimmer boxes", key="show_swim")
        show_gt = st.checkbox("Show the hand labels (dashed white boxes)", key="show_gt",
                              disabled=snippet is None) and snippet is not None
        sound = st.checkbox("Play a sound on alarm", value=True)
        realtime = st.checkbox("Play at real speed (30 fps)", value=True)
        save = st.checkbox("Save alarm snapshots to disk", value=False,
                           help="Off by default. Saves PNGs on the machine running the app (for the web link, "
                                f"that is the app's server): {C.SNAPSHOT_DIR}")

st.title("Drowning Detection Prototype")
st.markdown('<div class="subtitle">YOWOv2 · Test set evaluation</div>'
            f'<div class="quiet">{DISCLAIMER}</div>', unsafe_allow_html=True)
tab_detect, tab_perf, tab_data = st.tabs(["Drowning Detection", "Model Performance", "Data"])

# --------------------------------------------------------------------------------------------------
# tab 1: detection
# --------------------------------------------------------------------------------------------------
sel_key = (source, snippet or (upload.file_id if upload else None), tuple(s["name"] for s in sels))
can_run = not (source == SOURCES[1] and upload is None)

with tab_detect:
    b1, b2, _ = st.columns([1, 1, 5])
    run = b1.button("Start", type="primary", disabled=not can_run)
    b2.button("Stop")  # any click reruns the script, which stops the loop
    banner_ph, sound_ph = st.empty(), st.empty()
    slots = []
    if not compare:
        col_v, col_s = st.columns([1, 1], gap="large")
        with col_v:
            slots.append(dict(pill=st.empty(), frame=st.empty(), note=st.empty()))
        with col_s:
            st.subheader("Live check against hand labels" if snippet else "Live detections")
            slots[0]["score"] = st.empty()
            table_ph = st.empty()
            st.caption("One row per box on the current frame. Correct = overlaps the hand label by ≥ 50%."
                       if snippet else "One row per box on the current frame.")
        chart_area = col_v
    else:
        table_ph = None
        for col, s in zip(st.columns(2, gap="large"), sels):
            with col:
                st.markdown(f'<div class="modelhead">{s["short"]}</div>', unsafe_allow_html=True)
                slots.append(dict(pill=st.empty(), frame=st.empty(), note=st.empty(), score=st.empty()))
        chart_area = st.container()
    with chart_area:
        st.markdown(LEGEND if snippet else LEGEND.replace(
            '<span><span class="k" style="border-color:#fff;border-style:dashed;border-width:1px"></span>'
            'Dashed white = hand label</span>', ''), unsafe_allow_html=True)
        st.markdown("##### Drowning confidence over time")
        chart_ph, chart_cap, status_ph = st.empty(), st.empty(), st.empty()
    log_ph = st.empty()
    summary_ph = st.container()


def draw_chart(runs):
    """Highest drowning confidence per prediction, with threshold, alarm-timer periods and alarms."""
    single = len(runs) == 1
    total = max([clip_len or 0] + [r["seconds"] for r in runs]) or 10
    x = alt.X("t:Q", title="time (s)", scale=alt.Scale(domain=[0, total], nice=False))
    y = alt.Y("c:Q", title="drowning confidence", scale=alt.Scale(domain=[0, 1]))
    layers = []
    gt = gt_timeline(snippet) if snippet else []
    if gt:
        layers.append(alt.Chart(pd.DataFrame(gt, columns=["t", "t2"]).assign(y0=0.0, y1=0.05)).mark_rect(
            color="#CBD5E1", opacity=0.8).encode(x=x, x2="t2:Q", y="y0:Q", y2="y1:Q",
                                                 tooltip=[alt.Tooltip("t:Q", title="hand label: drowning from (s)",
                                                                      format=".1f")]))
    if single and runs and runs[0]["states"]:
        st_ = runs[0]["states"]
        step = runs[0]["step"] / C.DATASET_FPS
        rect = [(t, (st_[i + 1][0] if i + 1 < len(st_) else t + step), s) for i, (t, s) in enumerate(st_)
                if s != "clear"]
        if rect:
            df = pd.DataFrame(rect, columns=["t", "t2", "state"])
            df["what"] = df.state.map({"watch": "alarm timer running", "alarm": "alarm active"})
            layers.append(alt.Chart(df).mark_rect(opacity=0.22).encode(
                x=x, x2="t2:Q", color=alt.Color("what:N", scale=alt.Scale(
                    domain=["alarm timer running", "alarm active"], range=[HEX["watch"], HEX["drown"]]), legend=None),
                tooltip=["what"]))
    conf = pd.concat([pd.DataFrame(r["conf"], columns=["t", "c"]).assign(model=r["short"]) for r in runs if r["conf"]]
                     or [pd.DataFrame(columns=["t", "c", "model"])])
    if single:
        layers += [alt.Chart(conf).mark_area(color=HEX["swim"], opacity=0.15).encode(x=x, y=y),
                   alt.Chart(conf).mark_line(color=HEX["swim"], strokeWidth=2).encode(
                       x=x, y=y, tooltip=[alt.Tooltip("t:Q", title="time (s)", format=".1f"),
                                          alt.Tooltip("c:Q", title="drowning confidence", format=".2f")])]
    else:
        dom = [r["short"] for r in runs]
        layers.append(alt.Chart(conf).mark_line(strokeWidth=2).encode(
            x=x, y=y, color=alt.Color("model:N", scale=alt.Scale(domain=dom, range=[HEX["swim"], HEX["model_b"]]),
                                      legend=alt.Legend(orient="top", title=None, labelLimit=0)),
            strokeDash=alt.StrokeDash("model:N", scale=alt.Scale(domain=dom, range=[[1, 0], [5, 3]]), legend=None),
            tooltip=["model", alt.Tooltip("t:Q", title="time (s)", format=".1f"),
                     alt.Tooltip("c:Q", title="drowning confidence", format=".2f")]))
    thr_df = pd.DataFrame({"c": [thr], "t": [total], "label": [f"threshold {thr:.2f}"]})
    layers += [alt.Chart(thr_df).mark_rule(strokeDash=[5, 4], color=HEX["muted"]).encode(y="c:Q"),
               alt.Chart(thr_df).mark_text(align="right", dx=-4, dy=-7, fontSize=11, color=HEX["muted"]).encode(
                   y="c:Q", x=x, text="label")]
    al = [(a["time"], r["short"], a["score"]) for r in runs for a in r["alarms"]]
    if al:
        adf = pd.DataFrame(al, columns=["t", "model", "score"])
        layers.append(alt.Chart(adf).mark_rule(color=HEX["drown"], strokeWidth=2).encode(
            x=x, tooltip=["model", alt.Tooltip("t:Q", title="alarm at (s)", format=".1f"),
                          alt.Tooltip("score:Q", title="confidence", format=".2f")]))
        layers.append(alt.Chart(adf.assign(c=1.0)).mark_text(text="ALARM", dy=-7, fontSize=10, fontWeight="bold",
                                                             color=HEX["drown"]).encode(x=x, y=y))
    chart_ph.altair_chart(alt.layer(*layers).properties(height=240), width="stretch", key=uid("chart"))
    parts = [f"dashed: threshold {thr:.2f}", "red: alarm"]
    if single:
        parts.insert(1, f"amber: {dur:.1f} s alarm timer running")
    if gt:
        parts.append("grey strip: hand-labelled drowning")
    chart_cap.caption("Line: highest drowning confidence per prediction · " + " · ".join(parts))


GROUPS = [("Supervised, all labels", "Supervised, all drowning labels", HEX["swim"]),
          ("Few labels, all drowning clips", "Few labels (semi-supervised), all 43 clips", "#A78BFA"),
          ("Few labels, half", "Few labels, half the clips", "#C4B5FD"),
          ("No drowning labels", "No drowning labels (anomaly)", HEX["clear"])]


def approach_bars():
    """Grouped bars: drowning AP@0.5 (solid) and mAP@0.5 (faded) for each approach, bracketed by label budget."""
    s = csv("fewlabel_summary.csv")
    rows, brackets, pos = [], [], 0.0
    for key, name, col in GROUPS:
        g = s[s.group == key]
        start = pos
        for r in g.itertuples():
            lab = {"YOWOv2 (trained from scratch)": "YOWOv2|(from scratch)", "YOWO fine-tuned": "YOWO|fine-tuned",
                   "Frozen video+pose + classifier": "Frozen|video+pose +|classifier",
                   "Anomaly network fine-tuned": "Anomaly|network|fine-tuned",
                   "Frozen YOWO features + classifier": "Frozen YOWO|features +|classifier",
                   "Frozen video+pose + classifier (5-pick mean)": "Frozen|video+pose +|classifier|(5-pick mean)",
                   "Best anomaly detector (pose + video)": "Best anomaly|detector|(pose + video)"}.get(r.model, r.model)
            for metric, v, x0, op in [("Drowning AP@0.5", r.AP50_drown, pos - 0.42, 1.0),
                                      ("mAP@0.5", r.mAP50, pos + 0.02, 0.4)]:
                rows.append(dict(x0=x0, x1=x0 + 0.4, xm=x0 + 0.2, v=v, metric=metric, model=r.model, label=lab,
                                 group=name, col=col, op=op, pos=pos, labels=r.labels))
            pos += 1
        brackets.append(dict(x0=start - 0.45, x1=pos - 0.55, xm=(start + pos - 1) / 2, group=name, col=col))
        pos += 0.7
    d, br = pd.DataFrame(rows), pd.DataFrame(brackets)
    x = alt.X("x0:Q", axis=None, scale=alt.Scale(domain=[-0.6, pos - 1.1], nice=False))
    ysc = alt.Scale(domain=[-34, 82], nice=False)
    yax = alt.Axis(values=[0, 20, 40, 60, 80], grid=True, gridColor=HEX["border"], domain=False, ticks=False,
                   labelColor=HEX["muted"])
    y = alt.Y("v:Q", title=None, scale=ysc, axis=yax)
    col = alt.Color("col:N", scale=None, legend=None)
    bars = alt.Chart(d).mark_rect(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=x, x2="x1:Q", y=alt.Y("zero:Q", title=None, scale=ysc, axis=yax), y2="v:Q", color=col,
        opacity=alt.Opacity("op:Q", scale=None),
        tooltip=["model", "group", alt.Tooltip("labels:N", title="drowning clips labelled"), "metric",
                 alt.Tooltip("v:Q", title="%", format=".1f")]).transform_calculate(zero="0")
    vals = alt.Chart(d).mark_text(dy=-6, fontSize=11).encode(
        x="xm:Q", y="v:Q", text=alt.Text("v:Q", format=".1f"),
        color=alt.condition("datum.op == 1", alt.value("#F1F5F9"), alt.value(HEX["muted"])))
    base = alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color=HEX["muted"]).encode(y="v:Q")
    names = alt.Chart(d[d.metric == "mAP@0.5"]).mark_text(baseline="top", fontSize=11, lineBreak="|",
                                                          color="#F1F5F9").encode(
        x="pos:Q", y=alt.datum(-2), text="label:N")
    br_line = alt.Chart(br).mark_rule(strokeWidth=2).encode(x="x0:Q", x2="x1:Q", y=alt.datum(-25), color=col)
    br_txt = alt.Chart(br).mark_text(baseline="top", fontSize=11, color=HEX["muted"]).encode(
        x="xm:Q", y=alt.datum(-27), text="group:N")
    return (bars + vals + base + names + br_line + br_txt).properties(height=470).configure_view(strokeWidth=0)


def draw_score(slot, res):
    with slot["score"].container():
        if not res["has_gt"]:
            st.info("No hand labels for uploaded videos, so the app can only show what the model says.")
        elif res["n_pred"] == 0:
            st.info("Waiting for the first prediction…" if res.get("running") else
                    "Press Start to evaluate this clip.")
        else:
            c1, c2 = st.columns(2)
            c1.metric("Drowning boxes correct", f"{res['tp']}", border=True,
                      help="Drowning boxes on a person labelled drowning")
            c2.metric("False drowning alarms", f"{res['fp']}", border=True,
                      help="Drowning boxes on a swimmer or on nobody")


def render_log(runs):
    alarms = [(r["short"], a) for r in runs for a in r["alarms"]]
    with log_ph.container():
        st.subheader(f"Alert log ({len(alarms)})")
        cols = st.columns(4)
        for i, (who, a) in enumerate(sorted(alarms, key=lambda x: x[1]["time"])):
            cols[i % 4].image(a["snapshot"], caption=(f"{who} · " if len(runs) > 1 else "")
                              + f"{fmt_t(a['time'])} · confidence {a['score']:.2f}"
                              + (f" · {a['verdict']}" if a.get("verdict") else ""), width=220)


def preview_frame():
    if snippet:
        f = np.array(Image.open(clip_frames(snippet)[0]).convert("RGB"))
        return draw(f, [], [tuple(x) for x in gt_lookup()(snippet, 1)] if show_gt else None)
    if upload is not None:
        first, _ = upload_info(upload)
        if first is not None:
            return draw(cv2.resize(square_crop(first, *crop), (C.IMG, C.IMG), interpolation=cv2.INTER_AREA), [])
    return None


def show_idle(note):
    img = preview_frame()
    for slot in slots:
        slot["pill"].markdown(pill_html("idle", "press Start"), unsafe_allow_html=True)
        if img is not None:
            slot["frame"].image(img, caption="Preview · frame 1 · 224×224 model input",
                                width=DISPLAY)
        else:
            slot["frame"].info("Upload a video in the sidebar, then press Start.")
        if note:
            slot["note"].caption(note)
        if "score" in slot:
            slot["score"].info("Press Start to evaluate this clip." if snippet else
                               "No hand labels for uploaded videos, so the app can only show what the model says.")
    if snippet:
        draw_chart([])


def run_video():
    runs = []
    for s in sels:
        if s["live"]:
            det = live_detector(s["name"]); det.reset()
        else:
            det = D.make_detector(s["name"], snippet)
        first = det.step if det.live else (min(det.by_frame) if det.by_frame else None)
        runs.append(dict(model=s["name"], short=s["short"], det=det, first=first, step=det.step,
                         tracker=AlarmTracker(duration_s=dur, max_gap_s=max(0.5, 2.5 * det.step / C.DATASET_FPS)),
                         boxes=[], state=("warm", ""), dets=[], conf=[], states=[], alarms=[], n_pred=0,
                         has_gt=bool(snippet), tp=0, fp=0, fn=0, last_rows=[], seconds=0.0, running=True))
    tmp = None
    if snippet:
        stream = gallery_source(snippet)
    else:
        tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(upload.name)[1], delete=False)
        tmp.write(upload.getbuffer()); tmp.close()
        stream = file_source(tmp.name, crop)

    gt_fn = gt_lookup() if snippet else None
    state = dict(key=sel_key, runs=runs, done=False, thr=thr, dur=dur, total=clip_len,
                 source=f"example {snippet}" if snippet else "uploaded video", last_frames=[None] * len(runs))
    st.session_state["result"] = state
    buf = collections.deque(maxlen=C.IMG)  # 224 frames > the 187 frames of history YOWOv2 needs
    t_start, wall = time.time(), time.time()
    for slot, r in zip(slots, runs):
        draw_score(slot, r)
    try:
        for n, crop_img in enumerate(stream, start=1):
            f224 = cv2.resize(crop_img, (C.IMG, C.IMG), interpolation=cv2.INTER_AREA)
            buf.append(f224)
            t = (n - 1) / C.DATASET_FPS
            gt = [tuple(x) for x in gt_fn(snippet, n)] if gt_fn else []
            for i, (slot, r) in enumerate(zip(slots, runs)):
                det = r["det"]
                new = (det.predict(list(buf)) if n % det.step == 0 else None) if det.live else det.predict(buf)
                if new is not None:
                    r["n_pred"] += 1
                    r["boxes"] = boxes = shown_boxes(new, thr)
                    for b in new:
                        r["dets"].append((round(t, 3), n, b.x1, b.y1, b.x2, b.y2,
                                          "drowning" if b.label else "swimming", round(b.score, 4)))
                    r["conf"].append((round(t, 2), max([b.score for b in new if b.label == 1], default=0.0)))
                    if r["has_gt"]:
                        rows, *_ = check([b for b in boxes if b.label == 1 or show_swim], gt)
                        _, tp, fp, fn = check(boxes, gt)  # counts use every shown box
                        r["tp"] += tp; r["fp"] += fp; r["fn"] += fn
                    else:
                        rows = [{"Model says": "drowning" if b.label else "swimming", "Confidence": round(b.score, 2)}
                                for b in boxes if b.label == 1 or show_swim]
                    r["last_rows"] = rows
                    draw_score(slot, r)
                    if table_ph is not None:
                        table_ph.dataframe(table_view(rows), hide_index=True, width="stretch", key=uid("tbl"))
                    drown = [(b.x1, b.y1, b.x2, b.y2, b.score) for b in boxes if b.label == 1]
                    for a in r["tracker"].update(t, drown):
                        verdict = None
                        if r["has_gt"]:
                            hit = any(int(g[4]) == 1 and iou(a.box, g[:4]) >= 0.5 for g in gt)
                            verdict = "correct: labelled drowning" if hit else "false alarm"
                        snap = draw(f224, [b for b in boxes if b.label == 1], gt if r["has_gt"] else None)
                        r["alarms"].append(dict(time=t, score=a.score, snapshot=snap, verdict=verdict))
                        banner_ph.markdown(
                            '<div class="alert"><b>Drowning alarm</b> '
                            + ("" if len(runs) == 1 else f"({r['short']}) ")
                            + f"at {fmt_t(t)}: called drowning for ≥ {dur:.1f} s, confidence {a.score:.2f}"
                            + (f" · {verdict}" if verdict else "") + "</div>", unsafe_allow_html=True)
                        if sound:
                            sound_ph.audio(beep(pad=_uid[0] + len(r["alarms"])), format="audio/wav", autoplay=True)
                            _uid[0] += 1
                        if save:
                            os.makedirs(C.SNAPSHOT_DIR, exist_ok=True)
                            Image.fromarray(snap).save(os.path.join(C.SNAPSHOT_DIR,
                                                                    f"alarm_{int(time.time())}_{t:.1f}s.png"))
                        render_log(runs)
                    r["state"] = alarm_state(r["tracker"], t, dur)
                    r["states"].append((t, r["state"][0]))
                if r["n_pred"] == 0:
                    if r["first"] is None:
                        r["state"] = ("warm", "no saved scores for this clip")
                    else:
                        why = ("saved scores start" if not det.live else "first prediction")
                        r["state"] = ("warm", f"{why} at frame {r['first']} · {fmt_t((r['first'] - 1) / C.DATASET_FPS)}")
                    if n == 1 and not det.live:
                        slot["note"].caption("Saved scores start at frame 187 (6.2 s of history needed).")
                    elif n == 1:
                        slot["note"].empty()
                elif r["n_pred"] == 1 and new is not None:
                    slot["note"].empty()
                slot["pill"].markdown(pill_html(*r["state"]), unsafe_allow_html=True)
                img = draw(f224, [b for b in r["boxes"] if b.label == 1 or show_swim], gt if show_gt else None)
                state["last_frames"][i] = img
                slot["frame"].image(img, caption=f"{fmt_t(t)} · frame {n}", width=DISPLAY)
                r["seconds"] = t
            if n % 10 == 0:
                el = time.time() - t_start
                status_ph.caption(f"{n / el:.1f} frames/s processed · "
                                  + " · ".join(f"{r['n_pred'] / el:.1f} predictions/s" for r in runs)
                                  + f" · device {D.pick_device().type.upper()}")
                draw_chart(runs)
            if realtime:
                wall += 1 / C.DATASET_FPS
                time.sleep(max(0.0, wall - time.time()))
    finally:
        if tmp is not None:
            os.remove(tmp.name)  # the uploaded video is deleted as soon as the run ends
    for r in runs:
        r["running"] = False
    state["done"] = True
    draw_chart(runs)


def show_result(state):
    runs = state["runs"]
    for slot, r, img in zip(slots, runs, state["last_frames"]):
        r["running"] = False
        slot["pill"].markdown(pill_html(*r["state"]) if r["n_pred"] else pill_html("idle", "stopped before the first "
                                                                                    "prediction"),
                              unsafe_allow_html=True)
        if img is not None:
            slot["frame"].image(img, caption=f"Last frame shown · {fmt_t(r['seconds'])}", width=DISPLAY)
        draw_score(slot, r)
    if table_ph is not None and runs[0]["last_rows"]:
        table_ph.dataframe(table_view(runs[0]["last_rows"]), hide_index=True, width="stretch", key=uid("tbl"))
    draw_chart(runs)
    if any(r["alarms"] for r in runs):
        render_log(runs)
    with summary_ph:
        st.divider()
        played, total = max(r["seconds"] for r in runs), state.get("total")
        if state.get("done"):
            st.subheader("Summary")
        else:
            st.subheader("Summary (stopped early)")
            st.caption(f"Stopped at {fmt_t(played)}" + (f" of {fmt_t(total)}" if total else "")
                       + ": numbers cover only the part played.")
        st.caption(f"{state['source']} · threshold {state['thr']} · alarm after {state['dur']} s")
        rows = []
        for r in runs:
            row = {"Model": r["short"], "Alarms": len(r["alarms"]),
                   "First alarm": fmt_t(r["alarms"][0]["time"]) if r["alarms"] else "none"}
            if r["has_gt"]:
                n_ok = sum((a.get("verdict") or "").startswith("correct") for a in r["alarms"])
                row["Alarms on real drowning"] = (f"{n_ok} of {len(r['alarms'])}" if r["alarms"]
                                                               else "no alarms")
                if r["n_pred"] == 0:
                    pr = "not scored yet"
                elif r["tp"] + r["fp"] == 0:
                    pr = "no drowning boxes shown"
                else:
                    prec = r["tp"] / (r["tp"] + r["fp"])
                    rec = (f"{r['tp'] / (r['tp'] + r['fn']):.0%}" if r["tp"] + r["fn"]
                           else "n/a (no labelled drowning)")
                    pr = f"{prec:.0%} / {rec}"
                row["Precision / recall"] = pr
            else:
                row["Video analysed"] = fmt_t(r["seconds"])
            rows.append(row)
        if len(runs) == 1:
            m = st.columns(len(rows[0]) - 1)
            for c, (k, v) in zip(m, list(rows[0].items())[1:]):
                c.metric(k, v, border=True,
                         help="Drowning boxes, over every prediction in this clip, at the chosen threshold" if "Precision" in k else None)
        else:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        for r in runs:
            if r["alarms"]:
                st.write(("" if len(runs) == 1 else f"{r['short']}: ") + "alarm times "
                         + ", ".join(fmt_t(a["time"]) for a in r["alarms"]))
        dets = pd.concat([pd.DataFrame(r["dets"], columns=["time_s", "frame", "x1", "y1", "x2", "y2", "label", "score"])
                          .assign(model=r["model"]) for r in runs])
        dets = dets[["model"] + [c for c in dets.columns if c != "model"]]
        st.download_button("Download all detections (CSV)", dets.to_csv(index=False).encode(), "detections.csv",
                           "text/csv", disabled=dets.empty)
        st.caption("Box coordinates are in the 224×224 analysed square. Every box with confidence ≥ 0.05 is included.")


with tab_detect:
    if run:
        run_video()
    res = st.session_state.get("result")
    if res and res["key"] == sel_key:
        show_result(res)
    elif not run:
        note = ("Example clips are already 224×224 crops; nothing is cut off."
                if snippet else None)
        show_idle(note)

# --------------------------------------------------------------------------------------------------
# tab 2: model performance
# --------------------------------------------------------------------------------------------------
with tab_perf:
    st.subheader("How the models are scored")
    st.markdown(
        "All models are scored on the same **372 test frames** from **10 test clips** that no model saw in "
        "training.\n"
        "- **Drowning AP@0.5**: area under the precision–recall curve for drowning boxes. A box counts as correct "
        "if it overlaps a labelled drowning person by at least 50% (IoU ≥ 0.5). Higher is better; this is the main score.\n"
        "- **mAP@0.5**: the average of the swimming and drowning AP.\n"
        "- **Drowning recall at 80% precision**: the share of drowning people found while at least 4 of 5 alarms are right.\n"
        "- **False drowning boxes per minute**: drowning boxes on swimmers or empty water.\n"
        "- **No-information baselines** give every detected person the same or a random drowning score. "
        "A method must beat them to show it learned anything about drowning.")

    st.subheader("Drowning AP@0.5 and mAP@0.5 (%) by approach")
    st.caption("Supervised models use every drowning label; few-label models use all or half of the 43 drowning "
               "clips; the anomaly method uses none. mAP@0.5 averages the swimming and drowning classes.")
    st.markdown(f'<div class="legend"><span><span class="k" style="background:{HEX["muted"]};border-color:'
                f'{HEX["muted"]}"></span>Drowning AP@0.5 (solid bar of each pair)</span><span><span class="k" '
                f'style="background:{HEX["muted"]}66;border-color:transparent"></span>mAP@0.5 (faded bar)</span></div>',
                unsafe_allow_html=True)
    st.altair_chart(approach_bars(), width="stretch")

    st.subheader("Every approach at a glance")
    s = csv("fewlabel_summary.csv").rename(columns={
        "group": "Group", "model": "Model", "labels": "Drowning labels", "mAP50": "mAP@0.5 (%)",
        "AP50_drown": "Drowning AP@0.5 (%)", "drown_recall_at_P80": "Recall at 80% precision (%)",
        "drown_best_F1": "Best F1 (%)", "false_drown_per_min": "False drowning boxes / min"})
    st.dataframe(s, hide_index=True, width="stretch")
    st.caption("Few-label rows use the same labelled clips (pick 0) unless marked as a 5-pick mean.")

    st.subheader("Semi-supervised: how many drowning labels are needed?")
    curve = csv("fewlabel_curve.csv")
    view = st.radio("Show", ["Same labelled clips for every method (one run each)",
                             "Frozen methods: mean of 5 random picks of labelled clips"], horizontal=True)
    if view.startswith("Same"):
        cd, ycol = curve, "drown_AP_seed0"
    else:
        cd, ycol = curve[curve.method.isin(["Frozen video+pose + classifier", "Frozen YOWO features + classifier"])], "drown_AP_mean"
    cd = cd.assign(label=cd.pct.astype(str) + "%")
    order = [f"{p}%" for p in C.SEMI_PCTS]
    dom = ["Frozen video+pose + classifier", "YOWO fine-tuned", "Anomaly network fine-tuned", "Frozen YOWO features + classifier"]
    rng = ["#38BDF8", "#F472B6", "#10B981", "#A78BFA"]
    lines = alt.Chart(cd).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=alt.X("label:N", sort=order, title="Share of the 43 drowning clips labelled"),
        y=alt.Y(f"{ycol}:Q", title="Drowning AP@0.5 (%)", scale=alt.Scale(domain=[0, 70])),
        color=alt.Color("method:N", scale=alt.Scale(domain=dom, range=rng), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["method", "label", "clips", alt.Tooltip(f"{ycol}:Q", title="drowning AP (%)"),
                 alt.Tooltip("drown_AP_sd:Q", title="SD over picks")])
    refs = pd.DataFrame({"y": [64.8, 31.8, 21.1], "name": ["YOWOv2, all labels (64.8)", "Constant score (31.8)",
                                                          "Random score (21.1)"]})
    rule = alt.Chart(refs).mark_rule(strokeDash=[5, 4], color=HEX["muted"]).encode(y="y:Q", tooltip=["name"])
    txt = alt.Chart(refs).mark_text(align="left", dx=4, dy=-6, color=HEX["muted"], fontSize=11).encode(
        y="y:Q", x=alt.value(4), text="name")
    st.altair_chart((rule + txt + lines).properties(height=380), width="stretch")
    st.caption("Fine-tuned methods ran once each. Pick 0 was an unlucky pick: the frozen methods score below their "
               "5-pick average on it at every percentage.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Supervised models (all labels)")
        cmp_ = csv("comparison.csv").set_index("model").T
        keep = {"best_epoch": "Best epoch", "mAP50": "mAP@0.5 (%)", "AP50_drown": "Drowning AP@0.5 (%)",
                "AP50_swim": "Swimming AP@0.5 (%)", "drown_recall_at_P80": "Recall at 80% precision (%)",
                "drown_best_F1": "Best F1 (%)", "drown_vs_swim_AUC": "Drowning vs swimming AUC",
                "drown_videos_alarmed": "Drowning videos alarmed (of 8)", "fps_mac_gpu": "Predictions/s, Mac GPU",
                "GFLOPs": "GFLOPs per prediction"}
        st.dataframe(cmp_.loc[list(keep)].rename(index=keep), width="stretch")
    with c2:
        st.subheader("Drowning AP for each test video")
        pv = csv("per_video.csv")
        st.altair_chart(alt.Chart(pv).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("video:N", title=None), x=alt.X("AP50_drown:Q", title="Drowning AP@0.5 (%)", scale=alt.Scale(domain=[0, 100])),
            yOffset="model:N", color=alt.Color("model:N", scale=alt.Scale(range=["#38BDF8", "#F472B6"]),
                                               legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["model", "video", "AP50_drown"]).properties(height=330), width="stretch")

    st.subheader("Anomaly detection (trained on swimming only)")
    an = csv("anomaly.csv")
    an = an[~an.method.isin(["YOWOv2-tiny", "2Dseq-tiny"])][
        ["method", "mAP50", "AP50_drown", "drown_recall_at_P80", "drown_best_F1", "oracle_AUC", "false_drown_per_min"]]
    st.dataframe(an.rename(columns={"method": "Method", "mAP50": "mAP@0.5 (%)", "AP50_drown": "Drowning AP@0.5 (%)",
                                    "drown_recall_at_P80": "Recall at 80% precision (%)", "drown_best_F1": "Best F1 (%)",
                                    "oracle_AUC": "AUC on true person boxes (0.5 = chance)",
                                    "false_drown_per_min": "False drowning boxes / min"}),
                 hide_index=True, width="stretch")
    st.caption("No label-free anomaly method beats the constant-score baseline (31.8%). Letters: A = more normal "
               "swimming data, B = better person detector, C = per-clip normalisation, D = 2-second track average, "
               "P = pose features.")

    fig3 = os.path.join(REPORT, "fewlabel", "fig3_frames.png")
    if os.path.exists(fig3):
        st.subheader("The same test moments: a catch, a miss and a false alarm")
        st.image(fig3, width="stretch")

# --------------------------------------------------------------------------------------------------
# tab 3: data
# --------------------------------------------------------------------------------------------------
with tab_data:
    st.subheader("The dataset")
    st.markdown(
        "We use the **Lifeguard dataset** from the drowning-detection project of Nicklaser (2024). It contains short "
        "clips cut from public YouTube videos of pools. Each clip is a square 224×224 crop around the people of interest, "
        "at 30 frames per second. Every person in the crop has a box labelled **swimming** or **drowning**: boxes "
        "were drawn by hand on every 6th frame, and the annotation tool (CVAT) interpolated them for the frames in "
        "between. The author split the clips into 9 train/test splits; all our results use one of them.")
    ex = os.path.join(REPORT, "examples", "swim_vs_drown_grid.png")
    if os.path.exists(ex):
        st.image(ex, caption="Labelled examples: swimming (blue, top) and drowning (red, bottom), six videos each.",
                 width="stretch")

    st.subheader("Training and test split (leak-free)")
    st.dataframe(pd.DataFrame([
        ["Training", 72, 52, "46 with drowning, 26 swimming only", "All boxes; 4,533 swimmer boxes and 1,587 drowning boxes "
         "sampled every 2nd frame for the feature-based methods"],
        ["Test", 10, 10, "8 with drowning, 2 swimming only", "372 frames scored: every 6th frame from frame 187 "
         "(the first frame with 6.2 s of history)"],
    ], columns=["Set", "Clips", "YouTube videos", "Content", "Frames used"]), hide_index=True, width="stretch")
    st.markdown(
        "**Leak-free:** in the author's original split, 4 of the 10 test videos also had clips in training (same "
        "YouTube video, sometimes the same seconds). We removed every training clip from those videos "
        "(81 → 72 training clips) and retrained every model, so no test video is ever seen in training.")

    st.subheader("How each model was trained")
    TRAIN_ROWS = [
        ["YOWOv2-tiny", "Supervised", "COCO 2D + Kinetics 3D backbones", "All swim and drown labels",
         "5 epochs, batch 16, lr 1e-4 halved at epochs 2–4", "14.1 h"],
        ["2Dseq-tiny", "Supervised", "Same backbones + ConvLSTM memory", "All swim and drown labels",
         "5 epochs, 48-frame sequences (every 3rd frame)", "11.1 h"],
        ["Anomaly detection", "No drowning labels", "Frozen 3D-ShuffleNetV2 + YOLO11s-pose; person detector",
         "Swimmers only", "Model of normal swimming (kNN, Mahalanobis, Isolation Forest)", "minutes"],
        ["Frozen features + classifier", "Semi-supervised", "Same frozen networks as anomaly",
         "Swimmers + some drowning clips", "Logistic regression", "seconds"],
        ["Anomaly net fine-tuned", "Semi-supervised", "3D-ShuffleNetV2, all layers trained",
         "Swimmers + some drowning clips", "6 epochs, batch 16, AdamW", "42–70 min"],
        ["YOWO fine-tuned", "Semi-supervised", "Person detector, all layers trained",
         "All clips; unlabelled drowning kept as \"person, class unknown\"", "2 epochs, batch 16", "3–3.7 h"],
    ]
    head = "".join(f"<th>{h}</th>" for h in ["Model", "Type", "Starting point", "Labels used", "Training", "Time (M3)"])
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in TRAIN_ROWS)
    st.markdown(f'<table class="ttable"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>',
                unsafe_allow_html=True)

    st.subheader("Validation")
    st.markdown(
        "- Every model is scored with the same evaluation code on the same 372 test frames.\n"
        "- Supervised models: the best of 5 epochs by test mAP is reported, which flatters them a little.\n"
        "- Semi-supervised fine-tuned models: the last epoch is reported, with no tuning.\n"
        "- Anomaly and frozen-classifier methods: the alarm threshold is set on 7 swim-only training videos held out "
        "from fitting (95th percentile of their scores), never on test data.\n"
        "- Only one fold with 10 test clips is used, so differences of a few points can be noise.")

    st.subheader("Progressive addition of drowning footage (semi-supervised)")
    st.markdown(
        "Labels are added a whole clip at a time: labelling a clip means labelling every drowning person in it. "
        "Clips are drawn at random with a fixed seed, and each larger set contains the smaller ones. Swimmer data "
        "never changes; only the number of labelled drowning clips grows.")
    st.dataframe(pd.DataFrame({
        "Drowning clips labelled": [f"{p}%" for p in C.SEMI_PCTS],
        "Clips (of 43)": [2, 4, 9, 13, 17, 22, 43],
        "Drowning boxes (pick 0)": [96, 201, 356, 456, 553, 732, 1587],
        "Drowning clips hidden from YOWO": [44, 42, 37, 33, 29, 24, 0],
    }), hide_index=True, width="stretch")
    st.caption("46 training clips contain drowning; 43 have drowning boxes in the sampled frames, so the "
               "feature-based methods use 43 and YOWO sees all 46 at 100%. Frozen methods were run with 5 different "
               "random picks per percentage; fine-tuned methods once, on pick 0.")

    st.subheader("Caveats")
    st.markdown(
        "- The person detector used by the anomaly and feature-based methods was trained on all people, including "
        "drowning people labelled simply as 'person'.\n"
        "- People in these clips are small (about 34 pixels tall), which limits what any model can see.\n"
        "- Results are from one fold. The author's 9-fold average mAP@0.5 for YOWOv2-tiny is 49.8%, against 59.9% on our test split.")


st.caption(DISCLAIMER + " Videos are processed on the server running this app (Streamlit Community Cloud for the web "
           "link). An uploaded video is written to a temporary file on that server for the run and deleted when the "
           "run ends; nothing is kept unless you turn on saving.")
