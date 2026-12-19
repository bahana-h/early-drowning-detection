"""Paths and the list of models the app offers. Edit the checkpoint paths here."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "external", "drowning-detection")
RESULTS = os.path.join(ROOT, "results")
FRAMES_DIR = os.path.join(REPO, "dataset_lifeguard", "frames")
TEST_LIST = os.path.join(REPO, "dataset_utils", "splitlists", "3_test.csv")
SNAPSHOT_DIR = os.path.join(ROOT, "app", "saved_alerts")  # used only if the user turns saving on

DATASET_FPS = 30.0   # the Lifeguard clips are 30 frames per second
IMG = 224            # model input size


def ckpt(config, epoch):
    return os.path.join(REPO, "temp", config, "3", f"yowo_v2_tiny_epoch_{epoch}.pth")


SEMI_PCTS = [5, 10, 20, 30, 40, 50, 100]

# Models that run live on any video (uploaded, webcam or gallery).
LIVE_MODELS = {
    "YOWOv2-tiny (supervised, all labels)": dict(kind="yowo", config="YOWOv2_tiny_mac_noleak",
                                                 checkpoint=ckpt("YOWOv2_tiny_mac_noleak", 5)),
    "2Dseq-tiny (supervised, all labels)": dict(kind="2dseq", config="2Dseq_tiny_mac_noleak",
                                                checkpoint=ckpt("2Dseq_tiny_mac_noleak", 4)),
}
for p in SEMI_PCTS:
    LIVE_MODELS[f"Semi-supervised: YOWO fine-tuned, {p}% of drowning clips labelled"] = dict(
        kind="yowo", config=f"YOWOv2_tiny_mac_semi{p}", checkpoint=ckpt(f"YOWOv2_tiny_mac_semi{p}", 2))

# Models whose results were computed offline on the 10 test clips; they need a multi-stage pipeline
# (person detector + video features + pose + classifier), so the app replays their saved detections.
REPLAY_MODELS = {
    "Anomaly detection: pose + video, no drowning labels (best label-free method)": dict(
        file=os.path.join(RESULTS, "AnomalyPose_pose_vn_f3", "dets_epoch5.csv"), variant=None),
}
for p in SEMI_PCTS:
    REPLAY_MODELS[f"Semi-supervised: frozen video+pose features + classifier, {p}% labelled"] = dict(
        file=os.path.join(RESULTS, "AnomalyFewshot", f"dets_p{p}_s0.csv"), variant="few-shot")
for p in SEMI_PCTS:
    REPLAY_MODELS[f"Semi-supervised: anomaly network fine-tuned, {p}% labelled"] = dict(
        file=os.path.join(RESULTS, "AnomalyFewshot", "finetune", f"dets_p{p}_s0.csv"), variant="finetune")
