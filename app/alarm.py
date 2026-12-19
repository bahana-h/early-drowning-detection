"""Alarm logic: a person must be called 'drowning' continuously for `duration_s` seconds.

Drowning boxes from successive predictions are linked into tracks by box overlap. A track's streak
survives short gaps (up to `max_gap_s`) so one missed prediction does not reset it. Each track raises
at most one alarm.
"""
from dataclasses import dataclass, field


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    tid: int
    box: tuple
    start: float      # time the current drowning streak began
    last: float       # last time it was seen drowning
    alarmed: bool = False


@dataclass
class Alarm:
    time: float
    track_id: int
    box: tuple
    score: float


@dataclass
class AlarmTracker:
    duration_s: float = 2.0
    max_gap_s: float = 0.5
    iou_min: float = 0.2
    tracks: list = field(default_factory=list)
    _next: int = 0

    def update(self, t, drown_boxes):
        """t: time in seconds. drown_boxes: list of (x1, y1, x2, y2, score) already above the threshold.
        Returns the list of new Alarms raised at this time."""
        self.tracks = [tr for tr in self.tracks if t - tr.last <= self.max_gap_s]
        free = list(self.tracks)
        new = []
        for b in sorted(drown_boxes, key=lambda b: -b[4]):
            box = tuple(b[:4])
            best = max(free, key=lambda tr: iou(tr.box, box), default=None)
            if best is not None and iou(best.box, box) >= self.iou_min:
                free.remove(best)
                tr = best
                tr.box, tr.last = box, t
            else:
                tr = Track(self._next, box, start=t, last=t)
                self._next += 1
                self.tracks.append(tr)
            if not tr.alarmed and t - tr.start >= self.duration_s - 1e-9:
                tr.alarmed = True
                new.append(Alarm(t, tr.tid, box, float(b[4])))
        return new
