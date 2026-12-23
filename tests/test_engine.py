import numpy as np

from invigilo.engine import CLIP_AFTER, CLIP_BEFORE, Session, Tracker
from invigilo.reports import attention_score, summarise
from invigilo.vision import distinct

IMG = np.zeros((480, 640, 3), np.uint8)


class Sink:
    def __init__(self):
        self.events, self.clips = [], {}

    def open_event(self, attempt, kind, start, jpeg=None):
        self.events.append([kind, start, None])
        return len(self.events) - 1

    def close_event(self, event, end):
        self.events[event][2] = end

    def save_clip(self, attempt, event, frames):
        assert event not in self.clips
        self.clips[event] = [t for t, _ in frames]


def run(session, start, seconds, level=0.001, objects=False):
    """Feed frames at 4 per second"""
    for t in np.arange(start, start + seconds, 0.25):
        frame = (float(t), b'jpeg', IMG, level)
        if objects:
            session.detect_objects(frame)
        session.process(frame)


def ready(vision):
    session = Session(1, vision, Sink())
    run(session, 0, 5)
    assert session.calibrated
    session.start()
    return session


def test_tracker_ignores_brief_conditions():
    tracker = Tracker()
    assert tracker.update({'a'}, 0) == [] and tracker.update({'a'}, 0.5) == []
    assert tracker.update(set(), 1.1) == [] and tracker.active() == []


def test_tracker_bridges_short_gaps():
    tracker = Tracker()
    tracker.update({'a'}, 0)
    assert tracker.update({'a'}, 1) == [('start', 'a', 0)]
    assert tracker.update(set(), 1.3) == []
    assert tracker.update({'a'}, 1.5) == []
    assert tracker.update(set(), 2) == [('end', 'a', 1.5)]


def test_nothing_is_recorded_before_the_exam_starts(vision):
    vision.phone = True
    session = Session(1, vision, Sink())
    run(session, 0, 10, objects=True)
    assert session.calibrated and session.sink.events == []


def test_turning_away_is_recorded_with_a_clip(vision):
    session = ready(vision)
    run(session, 5, 5)
    assert session.sink.events == []
    vision.head_x = 0.7
    run(session, 10, 3)
    vision.head_x = 0.5
    run(session, 13, 4)
    (kind, start, end), = session.sink.events
    assert kind == 'Head turned left' and 10 <= start < 10.6 and 12.5 < end < 13.6
    clip = session.sink.clips[0]
    assert start - CLIP_BEFORE <= clip[0] < start - CLIP_BEFORE + 0.3 and end + 0.5 < clip[-1] <= end + 1


def test_long_violation_gets_one_clip_of_limited_length(vision):
    session = ready(vision)
    vision.face_count = 0
    run(session, 10, 60)
    assert len(session.sink.events) == 1 and session.sink.events[0][2] is None
    clip = session.sink.clips[0]
    assert clip[-1] - clip[0] <= CLIP_BEFORE + CLIP_AFTER
    session.close()
    assert session.sink.events[0][2] == 69.75 and len(session.sink.clips) == 1


def test_phone_is_immediate_but_people_need_two_detections(vision):
    session = ready(vision)
    vision.phone, vision.people = True, 2
    frame = (10.0, b'jpeg', IMG, None)
    session.detect_objects(frame)
    session.process(frame)
    assert [e[0] for e in session.sink.events] == ['Phone detected']
    assert 'Multiple people' not in session.tracker.seen
    session.detect_objects(frame)
    session.process(frame)
    assert 'Multiple people' in session.tracker.seen


def test_noise_is_compared_with_the_background(vision):
    session = ready(vision)
    run(session, 5, 3, level=0.004)
    assert session.sink.events == []
    run(session, 8, 3, level=0.05)
    assert [e[0] for e in session.sink.events] == ['Speech / noise detected']


def test_calibrates_when_frames_are_sparse(vision):
    session = Session(1, vision, Sink())
    for t in range(0, 60, 2):
        session.process((float(t), b'', IMG, None))
    assert session.calibrated


def test_one_face_found_twice_counts_once():
    face, again, other = (100, 100, 300, 300), (110, 90, 290, 280), (400, 100, 500, 220)
    assert distinct([again, other, face]) == [face, other]


def event(kind, seconds, decision=None):
    return {'kind': kind, 'start': 100, 'end': 100 + seconds, 'decision': decision}


def test_reports():
    events = [event('Looking left', 2), event('Phone detected', 5), event('Mouth open', 1, 'dismissed')]
    assert attention_score(events[:1]) < attention_score(events[1:2])
    assert attention_score(events) == attention_score(events[:2])
    text = summarise({'started_at': 100, 'ended_at': 700}, events)
    assert '10 minutes' in text and '2 potential violations' in text and '2 flags still' in text
    assert text.index('phone') < text.index('looking') and 'mouth' not in text
    assert 'No violations' in summarise({'started_at': 100, 'ended_at': 160}, [])
