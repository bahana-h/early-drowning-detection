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
BLUE, RED, WHITE = (37, 125, 224), (236, 70, 71), (255, 255, 255)
DISPLAY = 448  # displayed size of the analysed square
REPORT = os.path.join(C.RESULTS, "report")

# --------------------------------------------------------------------------------------------------
# models offered
# --------------------------------------------------------------------------------------------------
APPROACHES = {
    "YOWOv2-tiny (supervised, all labels)": ("live", lambda p: "YOWOv2-tiny (supervised, all labels)"),
    "2Dseq-tiny (supervised, all labels)": ("live", lambda p: "2Dseq-tiny (supervised, all labels)"),
    "Semi-supervised: YOWO fine-tuned": (
        "live", lambda p: f"Semi-supervised: YOWO fine-tuned, {p}% of drowning clips labelled"),
    "Semi-supervised: frozen video+pose features + classifier": (
        "replay", lambda p: f"Semi-supervised: frozen video+pose features + classifier, {p}% labelled"),
    "Semi-supervised: anomaly network fine-tuned": (
        "replay", lambda p: f"Semi-supervised: anomaly network fine-tuned, {p}% labelled"),
    "Anomaly detection (no drowning labels)": (
        "replay", lambda p: "Anomaly detection: pose + video, no drowning labels (best label-free method)"),
}
SEMI = [k for k in APPROACHES if k.startswith("Semi")]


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
        out[APPROACHES["Anomaly detection (no drowning labels)"][1](0)] = a.loc["#4 Pose (A + B + C + P)", "AP50_drown"]
        names = {"YOWO fine-tuned": "Semi-supervised: YOWO fine-tuned",
                 "Frozen video+pose + classifier": "Semi-supervised: frozen video+pose features + classifier",
                 "Anomaly network fine-tuned": "Semi-supervised: anomaly network fine-tuned"}
        for r in csv("fewlabel_curve.csv").itertuples():
            if r.method in names:
                out[APPROACHES[names[r.method]][1](int(r.pct))] = r.drown_AP_seed0
    except Exception:
        pass
    return out


@st.cache_resource(show_spinner="Loading model…")
def live_detector(name):
    return D.make_detector(name)


@st.cache_data
def gallery():
    rows = [l.strip().split(",") for l in open(C.TEST_LIST) if l.strip()]
    return [(s, k == "d") for s, k in rows if os.path.isdir(os.path.join(C.FRAMES_DIR, s))]


@st.cache_resource
def gt_lookup():
    return D._repo_imports()[4].gt_boxes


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


# --------------------------------------------------------------------------------------------------
# video sources: 30 frames per second, square crop
# --------------------------------------------------------------------------------------------------
def square_crop(img, cx, cy, size):
    h, w = img.shape[:2]
    s = int(min(h, w) * size)
    x = int(np.clip(cx * w - s / 2, 0, w - s)); y = int(np.clip(cy * h - s / 2, 0, h - s))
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
    for f in sorted(glob.glob(os.path.join(C.FRAMES_DIR, snippet, "*.jpg"))):
        yield np.array(Image.open(f).convert("RGB"))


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
                     "Correct?": "✅ yes" if ok else "❌ no"})
    drown_gt = [g for g in gt if int(g[4]) == 1]
    found = sum(any(b.label == 1 and iou((b.x1, b.y1, b.x2, b.y2), g[:4]) >= 0.5 for b in boxes) for g in drown_gt)
    for g in drown_gt:
        if not any(b.label == 1 and iou((b.x1, b.y1, b.x2, b.y2), g[:4]) >= 0.5 for b in boxes):
            rows.append({"Model says": "—", "Confidence": None, "Hand label": "drowning",
                         "Correct?": "❌ missed"})
    return rows, tp, fp, len(drown_gt) - found


def draw(frame224, boxes, gt=None):
    img = cv2.resize(frame224, (DISPLAY, DISPLAY), interpolation=cv2.INTER_LINEAR)
    s = DISPLAY / C.IMG
    for x1, y1, x2, y2, lab in (gt or []):
        p1, p2 = (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s))
        for k in range(p1[0], p2[0], 8):  # dashed white rectangle = hand label
            cv2.line(img, (k, p1[1]), (min(k + 4, p2[0]), p1[1]), WHITE, 1)
            cv2.line(img, (k, p2[1]), (min(k + 4, p2[0]), p2[1]), WHITE, 1)
        for k in range(p1[1], p2[1], 8):
            cv2.line(img, (p1[0], k), (p1[0], min(k + 4, p2[1])), WHITE, 1)
            cv2.line(img, (p2[0], k), (p2[0], min(k + 4, p2[1])), WHITE, 1)
    for b in boxes:
        col = RED if b.label == 1 else BLUE
        p1, p2 = (int(b.x1 * s), int(b.y1 * s)), (int(b.x2 * s), int(b.y2 * s))
        cv2.rectangle(img, p1, p2, col, 2)
        txt = f"{'drowning' if b.label == 1 else 'swimming'} {b.score:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, p1[1])
        cv2.rectangle(img, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty), col, -1)
        cv2.putText(img, txt, (p1[0] + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    return img


def fmt_t(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


# --------------------------------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Video")
    source = st.radio("Source", ["Example from our dataset", "Upload a video"])
    snippet, upload, crop = None, None, (0.5, 0.5, 1.0)
    if source == "Example from our dataset":
        g = gallery()
        labels = [f"Test clip {i + 1}: {'drowning' if d else 'swimming only'} ({s[:11]})" for i, (s, d) in enumerate(g)]
        k = st.selectbox("Example clip", range(len(g)), format_func=lambda i: labels[i])
        snippet = g[k][0]
        st.caption("The 10 test clips of fold 3. No model saw these videos during training, "
                   "and they have hand labels, so the app can check every prediction.")
    else:
        upload = st.file_uploader("Pool video", type=["mp4", "mov", "avi", "m4v"])
        st.subheader("Area to analyse")
        st.caption("The models were trained on close-up square crops of a pool (people roughly 20–60 px tall "
                   "in a 224×224 crop). Choose a square around the area to watch.")
        cx = st.slider("Centre, left → right (%)", 0, 100, 50) / 100
        cy = st.slider("Centre, top → bottom (%)", 0, 100, 50) / 100
        size = st.slider("Square size (% of the shorter side)", 10, 100, 100) / 100
        crop = (cx, cy, size)

    st.header("Model")
    offered = [a for a, (kind, _) in APPROACHES.items() if kind == "live" or snippet]
    approach = st.selectbox("Approach", offered)
    if snippet is None:
        st.caption("Anomaly detection and two semi-supervised methods need an offline multi-stage pipeline, "
                   "so their saved results are only available for the example clips.")
    pct = st.select_slider("Drowning clips labelled in training", C.SEMI_PCTS, value=50) if approach in SEMI else 100
    model_name = APPROACHES[approach][1](pct)
    score = test_scores().get(model_name)
    if score is not None:
        st.caption(f"Drowning AP@0.5 on the 10 test clips: **{score:.1f}%** (fully supervised YOWOv2: 64.8%). "
                   "See the Model Performance tab.")
    if APPROACHES[approach][0] == "replay":
        st.caption("Replays detections saved from the offline evaluation (scored every 6th frame from frame 187).")

    with st.expander("Advanced settings"):
        thr = st.slider("Confidence threshold", 0.05, 0.95, 0.5, 0.05)
        dur = st.slider("Alarm when drowning lasts (seconds)", 0.0, 6.0, 2.0, 0.2)
        show_swim = st.checkbox("Show swimmer boxes", value=True)
        show_gt = st.checkbox("Show the hand labels (dashed white boxes)", value=False, disabled=snippet is None)
        sound = st.checkbox("Play a sound on alarm", value=True)
        realtime = st.checkbox("Play at real speed (30 fps)", value=True)
        save = st.checkbox("Save alarm snapshots to disk", value=False,
                           help=f"Off by default. When on, snapshots go to {C.SNAPSHOT_DIR}")

st.title("Drowning detection in pool video")
st.warning(DISCLAIMER, icon="⚠️")
tab_detect, tab_perf, tab_data = st.tabs(["Drowning Detection", "Model Performance", "Data"])

# --------------------------------------------------------------------------------------------------
# tab 1: detection
# --------------------------------------------------------------------------------------------------
with tab_detect:
    col_v, col_s = st.columns([3, 2])
    with col_v:
        b1, b2, _ = st.columns([1, 1, 4])
        run = b1.button("▶ Start", type="primary", disabled=(source == "Upload a video" and upload is None))
        b2.button("■ Stop")  # any click reruns the script, which stops the loop
        frame_ph, banner_ph, sound_ph = st.empty(), st.empty(), st.empty()
    with col_s:
        st.subheader("Is the model right?")
        score_ph, table_ph, status_ph, chart_ph = st.empty(), st.empty(), st.empty(), st.empty()
    log_ph = st.empty()
    summary_ph = st.container()


def draw_chart(res):
    if not res["conf"]:
        return
    df = pd.DataFrame(res["conf"], columns=["time (s)", "highest drowning confidence"])
    line = alt.Chart(df).mark_line(color="#ec4647", strokeWidth=2).encode(
        x="time (s):Q", y=alt.Y("highest drowning confidence:Q", scale=alt.Scale(domain=[0, 1])),
        tooltip=["time (s)", alt.Tooltip("highest drowning confidence:Q", format=".2f")])
    layers = [line, alt.Chart(pd.DataFrame({"y": [res["thr"]]})).mark_rule(strokeDash=[4, 4], color="#666666").encode(y="y:Q")]
    if res.get("gt_drown"):
        g = pd.DataFrame(res["gt_drown"], columns=["time (s)", "drowning in hand labels"])
        layers.insert(0, alt.Chart(g).mark_rect(color="#ec4647", opacity=0.12).encode(
            x="time (s):Q", x2="end:Q").transform_calculate(end="datum['time (s)'] + 0.2")
            .transform_filter("datum['drowning in hand labels'] > 0"))
    title = "Drowning confidence (dashed: threshold" + ("; shaded: labelled drowning)" if res.get("gt_drown") else ")")
    chart_ph.altair_chart(alt.layer(*layers).properties(height=200, title=title), width="stretch", key=uid("chart"))


def draw_score(res):
    if res["has_gt"]:
        tp, fp = res["tp"], res["fp"]
        c1, c2 = score_ph.container().columns(2)
        c1.metric("Drowning boxes correct", f"{tp}", help="Drowning boxes on a person labelled drowning")
        c2.metric("False drowning alarms", f"{fp}", help="Drowning boxes on a swimmer or on nobody")
    else:
        score_ph.info("No hand labels for uploaded videos, so the app can only show what the model says.")


def render_log(res):
    with log_ph.container():
        st.subheader(f"Alert log ({len(res['alarms'])})")
        cols = st.columns(4)
        for i, a in enumerate(res["alarms"]):
            cols[i % 4].image(a["snapshot"], caption=f"{fmt_t(a['time'])} · confidence {a['score']:.2f}"
                              + (f" · {a['verdict']}" if a.get("verdict") else ""), width=220)


def run_video():
    if APPROACHES[approach][0] == "live":
        det = live_detector(model_name)
        det.reset()
    else:
        det = D.make_detector(model_name, snippet)
    tmp = None
    if snippet:
        stream = gallery_source(snippet)
    else:
        tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(upload.name)[1], delete=False)
        tmp.write(upload.getbuffer()); tmp.close()
        stream = file_source(tmp.name, crop)

    gt_fn = gt_lookup() if snippet else None
    res = dict(model=model_name, source=f"example {snippet}" if snippet else "uploaded video", thr=thr, dur=dur,
               dets=[], conf=[], gt_drown=[], alarms=[], frames=0, seconds=0.0, has_gt=bool(snippet),
               tp=0, fp=0, fn=0, last_rows=[])
    st.session_state["result"] = res
    tracker = AlarmTracker(duration_s=dur, max_gap_s=max(0.5, 2.5 * det.step / C.DATASET_FPS))
    buf = collections.deque(maxlen=C.IMG)  # 224 frames > the 187 frames of history YOWOv2 needs
    boxes, n_pred, t_start, wall = [], 0, time.time(), time.time()
    draw_score(res)
    try:
        for n, crop_img in enumerate(stream, start=1):
            f224 = cv2.resize(crop_img, (C.IMG, C.IMG), interpolation=cv2.INTER_AREA)
            buf.append(f224)
            t = (n - 1) / C.DATASET_FPS
            gt = [tuple(x) for x in gt_fn(snippet, n)] if gt_fn else []
            new = (det.predict(list(buf)) if n % det.step == 0 else None) if det.live else det.predict(buf)
            if new is not None:
                n_pred += 1
                boxes = shown_boxes(new, thr)
                for b in new:
                    res["dets"].append((round(t, 3), n, b.x1, b.y1, b.x2, b.y2,
                                        "drowning" if b.label else "swimming", round(b.score, 4)))
                res["conf"].append((round(t, 2), max([b.score for b in new if b.label == 1], default=0.0)))
                verdict = None
                if res["has_gt"]:
                    rows, tp, fp, fn = check([b for b in boxes if b.label == 1 or show_swim], gt)
                    _, tp, fp, fn = check(boxes, gt)  # counts use every shown box
                    res["tp"] += tp; res["fp"] += fp; res["fn"] += fn
                    res["gt_drown"].append((round(t, 2), int(any(int(g[4]) == 1 for g in gt))))
                    res["last_rows"] = rows
                    draw_score(res)
                else:
                    rows = [{"Model says": "drowning" if b.label else "swimming", "Confidence": round(b.score, 2)}
                            for b in boxes if b.label == 1 or show_swim]
                    res["last_rows"] = rows
                table_ph.dataframe(pd.DataFrame(rows) if rows else pd.DataFrame({"Model says": ["nobody detected"]}),
                                   hide_index=True, width="stretch", key=uid("tbl"))
                drown = [(b.x1, b.y1, b.x2, b.y2, b.score) for b in boxes if b.label == 1]
                for a in tracker.update(t, drown):
                    if res["has_gt"]:
                        hit = any(int(g[4]) == 1 and iou(a.box, g[:4]) >= 0.5 for g in gt)
                        verdict = "correct: labelled drowning" if hit else "false alarm"
                    snap = draw(f224, [b for b in boxes if b.label == 1], gt if res["has_gt"] else None)
                    res["alarms"].append(dict(time=t, score=a.score, snapshot=snap, verdict=verdict))
                    banner_ph.error(f"DROWNING ALARM at {fmt_t(t)}: person called drowning for ≥ {dur:.1f} s "
                                    f"(confidence {a.score:.2f})" + (f". Check: {verdict}." if verdict else ""), icon="🚨")
                    if sound:
                        sound_ph.audio(beep(pad=_uid[0] + len(res["alarms"])), format="audio/wav", autoplay=True)
                        _uid[0] += 1
                    if save:
                        os.makedirs(C.SNAPSHOT_DIR, exist_ok=True)
                        Image.fromarray(snap).save(os.path.join(C.SNAPSHOT_DIR, f"alarm_{int(time.time())}_{t:.1f}s.png"))
                    render_log(res)
            frame_ph.image(draw(f224, [b for b in boxes if b.label == 1 or show_swim], gt if show_gt else None),
                           caption=f"{fmt_t(t)} · frame {n}", width=DISPLAY)
            res["frames"], res["seconds"] = n, t
            if n % 10 == 0:
                el = time.time() - t_start
                status_ph.caption(f"{n / el:.1f} frames/s processed · {n_pred / el:.1f} predictions/s · "
                                  f"device {D.pick_device().type.upper()} · alarms {len(res['alarms'])}")
                draw_chart(res)
            if realtime:
                wall += 1 / C.DATASET_FPS
                time.sleep(max(0.0, wall - time.time()))
    finally:
        if tmp is not None:
            os.remove(tmp.name)  # the uploaded video is never kept
    res["done"] = True


with tab_detect:
    if run:
        run_video()
    res = st.session_state.get("result")
    if res:
        if not run:
            draw_score(res)
            if res["last_rows"]:
                table_ph.dataframe(pd.DataFrame(res["last_rows"]), hide_index=True, width="stretch")
            draw_chart(res)
            if res["alarms"]:
                render_log(res)
        with summary_ph:
            st.divider()
            st.subheader("Summary" + ("" if res.get("done") else " (stopped early)"))
            st.caption(f"{res['model']} · {res['source']} · threshold {res['thr']} · alarm after {res['dur']} s")
            m = st.columns(4)
            m[0].metric("Alarms", len(res["alarms"]))
            m[1].metric("First alarm", fmt_t(res["alarms"][0]["time"]) if res["alarms"] else "none")
            if res["has_gt"]:
                n_ok = sum(a.get("verdict", "").startswith("correct") for a in res["alarms"])
                m[2].metric("Alarms on a labelled drowning person", f"{n_ok} of {len(res['alarms'])}")
                prec = res["tp"] / (res["tp"] + res["fp"]) if res["tp"] + res["fp"] else None
                rec = res["tp"] / (res["tp"] + res["fn"]) if res["tp"] + res["fn"] else None
                m[3].metric("Drowning boxes: precision / recall",
                            f"{prec:.0%} / {rec:.0%}" if prec is not None and rec is not None else "n/a",
                            help="Over every prediction in this clip, at the chosen threshold")
            else:
                m[2].metric("Video analysed", fmt_t(res["seconds"]))
            if res["alarms"]:
                st.write("Alarm times: " + ", ".join(fmt_t(a["time"]) for a in res["alarms"]))
            dets = pd.DataFrame(res["dets"], columns=["time_s", "frame", "x1", "y1", "x2", "y2", "label", "score"])
            dets.insert(0, "model", res["model"])
            st.download_button("Download all detections (CSV)", dets.to_csv(index=False).encode(), "detections.csv",
                               "text/csv", disabled=dets.empty)
            st.caption("Box coordinates are in the 224×224 analysed square. Every box with confidence ≥ 0.05 is included.")
    else:
        frame_ph.info("Choose a clip and a model in the sidebar, then press ▶ Start.")

# --------------------------------------------------------------------------------------------------
# tab 2: model performance
# --------------------------------------------------------------------------------------------------
with tab_perf:
    st.subheader("How the models are scored")
    st.markdown(
        "All models are scored on the same **372 test frames** from **10 test clips** (fold 3) that no model saw in "
        "training.\n"
        "- **Drowning AP@0.5**: area under the precision–recall curve for drowning boxes. A box counts as correct "
        "if it overlaps a labelled drowning person by at least 50% (IoU ≥ 0.5). Higher is better; this is the main score.\n"
        "- **mAP@0.5**: the average of the swimming and drowning AP.\n"
        "- **Drowning recall at 80% precision**: the share of drowning people found while at least 4 of 5 alarms are right.\n"
        "- **False drowning boxes per minute**: drowning boxes on swimmers or empty water.\n"
        "- **No-information baselines** give every detected person the same or a random drowning score. "
        "A method must beat them to show it learned anything about drowning.")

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
    rng = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    lines = alt.Chart(cd).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=alt.X("label:N", sort=order, title="Share of the 43 drowning clips labelled"),
        y=alt.Y(f"{ycol}:Q", title="Drowning AP@0.5 (%)", scale=alt.Scale(domain=[0, 70])),
        color=alt.Color("method:N", scale=alt.Scale(domain=dom, range=rng), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["method", "label", "clips", alt.Tooltip(f"{ycol}:Q", title="drowning AP (%)"),
                 alt.Tooltip("drown_AP_sd:Q", title="SD over picks")])
    refs = pd.DataFrame({"y": [64.8, 31.8, 21.1], "name": ["YOWOv2, all labels (64.8)", "Constant score (31.8)",
                                                          "Random score (21.1)"]})
    rule = alt.Chart(refs).mark_rule(strokeDash=[5, 4], color="#666666").encode(y="y:Q", tooltip=["name"])
    txt = alt.Chart(refs).mark_text(align="left", dx=4, dy=-6, color="#666666", fontSize=11).encode(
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
            yOffset="model:N", color=alt.Color("model:N", scale=alt.Scale(range=["#257de0", "#f47230"]),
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
        "at 30 frames per second, and every person in the crop has a hand-drawn box labelled **swimming** or "
        "**drowning** in every frame. The author split the clips into 9 folds; all our results use **fold 3**.")
    ex = os.path.join(REPORT, "examples", "swim_vs_drown_grid.png")
    if os.path.exists(ex):
        st.image(ex, caption="Labelled examples: swimming (blue, top) and drowning (red, bottom), six videos each.",
                 width="stretch")

    st.subheader("Training and test split (fold 3, leak-free)")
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
    st.dataframe(pd.DataFrame([
        ["YOWOv2-tiny (supervised)", "2D backbone pretrained on COCO, 3D backbone on Kinetics",
         "All swim and drown labels", "5 epochs, batch 16, learning rate 1e-4 halved at epochs 2, 3, 4", "14.1 h"],
        ["2Dseq-tiny (supervised)", "Same backbones plus a ConvLSTM memory",
         "All swim and drown labels", "5 epochs on 48-frame sequences (every 3rd frame)", "11.1 h"],
        ["Anomaly detection", "Frozen Kinetics 3D-ShuffleNetV2 + YOLO11s-pose; person detector (YOWOv2-tiny, one 'person' class)",
         "Swimmers only", "Fits a model of normal swimming (nearest neighbours, Mahalanobis or Isolation Forest)", "minutes"],
        ["Semi-supervised: frozen features + classifier", "Same frozen networks as anomaly detection, or the person detector's features",
         "Swimmers + some drowning clips", "Logistic regression", "seconds"],
        ["Semi-supervised: anomaly network fine-tuned", "3D-ShuffleNetV2, all layers trained",
         "Swimmers + some drowning clips", "6 epochs, batch 16, AdamW", "42–70 min"],
        ["Semi-supervised: YOWO fine-tuned", "Starts from the person detector, all layers trained",
         "All clips; unlabelled drowning people kept as 'person, class unknown'", "2 epochs, batch 16", "about 3–3.7 h"],
    ], columns=["Model", "Starting point", "Labels used", "Training", "Time on Apple M3"]), hide_index=True, width="stretch")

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
        "- Results are from one fold. The author's 9-fold average mAP@0.5 for YOWOv2-tiny is 49.8%, against 59.9% on our fold 3.")

st.caption(DISCLAIMER + " All video is processed on this computer; nothing is uploaded or kept unless you turn on saving.")
