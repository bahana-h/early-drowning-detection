# Early drowning detection

A web app that watches pool video and raises an alarm when a person looks like they are drowning. It compares
supervised, semi-supervised and anomaly-detection models trained on the Lifeguard dataset.

> **Research prototype.** Not a substitute for lifeguards or certified safety equipment.

**Try it:** https://early-drowning-detection.streamlit.app/

## What you can do

- **Drowning Detection tab:** pick one of 10 test clips or upload your own pool video, then choose a model.
  - Boxes show swimming (blue) and drowning (red) people with each box's confidence.
  - An alarm (banner, sound and log) goes off when the same person is called drowning for a set time.
  - On the example clips, the app checks every prediction against the hand labels.
- **Model Performance tab:** scores of every approach on the same 372 test frames.
- **Data tab:** the dataset, the leak-free train/test split, training and validation, and how drowning clips were
  added step by step in the semi-supervised experiments.

## Models

All models were tested on fold 3 of the Lifeguard dataset. Every training clip comes from a different YouTube
video than every test clip.

| Approach | Drowning labels used | Drowning AP@0.5 | Runs on |
|---|---|---|---|
| YOWOv2-tiny, supervised | all | 64.8% | any video |
| 2Dseq-tiny, supervised | all | 42.7% | any video |
| YOWO fine-tuned from a person detector (semi-supervised) | 5–100% of drowning clips | 15.1–59.0% | any video |
| Frozen video+pose features + classifier (semi-supervised) | 5–100% | 15.4–53.1% | example clips only |
| Anomaly network fine-tuned (semi-supervised) | 5–100% | 6.4–50.3% | example clips only |
| Anomaly detection (#4 Pose), trained on swimming only | none | 23.8% | example clips only |

"Example clips only" methods need a multi-stage offline pipeline, so the app replays their saved predictions for
the 10 test clips instead of running them live. The semi-supervised numbers are one run per percentage on the same
labelled clips; see the Model Performance tab for details.

## Run it on your own computer

Needs Python 3.11 or 3.12. Downloading the trained models takes about 450 MB.

```bash
git clone https://github.com/bahana-h/early-drowning-detection.git
cd early-drowning-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app uses an Apple GPU or an NVIDIA GPU when one is available, otherwise the CPU. To choose, set
`DROWNING_DEVICE=cpu`, `cuda` or `mps`. On a Mac CPU, YOWOv2 took about 10 seconds to process one example clip.

## Repository layout

| Path | Contents |
|---|---|
| `app/streamlit_app.py` | the app |
| `app/detectors.py` | every model behind one `predict(frames) -> boxes` interface |
| `app/alarm.py` | the alarm: links boxes into tracks and fires after a set duration (tests in `app/test_alarm.py`) |
| `app/inference_utils.py` | post-processing, the 2Dseq memory step and hand-label loading |
| `external/drowning-detection/` | model code from Nicklaser (2024), plus the trained checkpoints in `temp/` and the 10 test clips |
| `results/` | the score tables, figures and saved predictions shown in the app |

## Credits and licences

- The model code, the YOWOv2 and 2Dseq architectures for this task, and the Lifeguard dataset come from
  David Nicklaser, [Z5cc/drowning-detection](https://github.com/Z5cc/drowning-detection). Please cite it if you use
  this project:

  ```bibtex
  @misc{nicklaser2024drowning,
      title={Drowning Detection via Real-Time Spatio-Temporal Action Localization},
      author={Nicklaser, David},
      year={2024},
      url={https://github.com/Z5cc/drowning-detection}
  }
  ```

- That code includes [YOWOv2](https://github.com/yjh0410/YOWOv2) (Copyright (c) 2023 Jianhua Yang and Dai Kun,
  MIT License) and [ConvLSTM_pytorch](https://github.com/ndrplz/ConvLSTM_pytorch) (Copyright (c) 2017 Andrea
  Palazzi, MIT License).
- The example clips are frames from YouTube videos collected for the Lifeguard dataset and are included for
  research and demonstration only.
