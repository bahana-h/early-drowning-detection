"""Unit tests for the alarm logic.  Run:  .env/bin/python -m pytest app/test_alarm.py -q"""
from alarm import AlarmTracker, iou

BOX = (10, 10, 50, 50)


def feed(tr, times, box=BOX, score=0.9):
    out = []
    for t in times:
        out += tr.update(t, [(*box, score)] if box else [])
    return out


def test_iou():
    assert iou(BOX, BOX) == 1.0
    assert iou(BOX, (100, 100, 120, 120)) == 0.0


def test_alarm_after_duration():
    tr = AlarmTracker(duration_s=2.0)
    assert feed(tr, [round(i * 0.2, 1) for i in range(10)]) == []   # 0 .. 1.8 s: not yet
    a = feed(tr, [2.0])
    assert len(a) == 1 and a[0].time == 2.0


def test_only_one_alarm_per_track():
    tr = AlarmTracker(duration_s=1.0)
    alarms = feed(tr, [i * 0.2 for i in range(20)])
    assert len(alarms) == 1


def test_gap_resets_streak():
    tr = AlarmTracker(duration_s=2.0, max_gap_s=0.5)
    feed(tr, [0.0, 0.2, 0.4, 1.0, 1.2])                 # 0.6 s gap -> new streak starts at 1.0
    assert feed(tr, [1.4, 1.6, 1.8, 2.2, 2.6]) == []     # 2.6 - 1.0 = 1.6 s, not yet
    assert len(feed(tr, [3.0])) == 1                     # 3.0 - 1.0 = 2.0 s


def test_short_gap_is_tolerated():
    tr = AlarmTracker(duration_s=2.0, max_gap_s=0.5)
    feed(tr, [0.0, 0.2, 0.4])
    feed(tr, [0.8], box=None)                            # nothing at 0.8 (missed prediction)
    assert len(feed(tr, [0.8, 1.2, 1.6, 2.0])) == 1


def test_two_people_tracked_separately():
    tr = AlarmTracker(duration_s=1.0)
    a = []
    for i in range(10):
        t = i * 0.2
        boxes = [(*BOX, 0.9)] + ([(100, 100, 140, 140, 0.8)] if t >= 0.6 else [])
        a += tr.update(t, boxes)
    assert sorted(x.track_id for x in a) == [0, 1]
    assert sorted(round(x.time, 1) for x in a) == [1.0, 1.6]


def test_no_boxes_no_alarm():
    tr = AlarmTracker(duration_s=0.0)
    assert feed(tr, [0, 1, 2], box=None) == []
