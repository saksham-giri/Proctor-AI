"""
Live monitoring of several candidates at once.

Browsers upload webcam frames, and only the newest frame of each candidate is kept.
One thread runs the face checks and another the slower object detection, each always
taking the candidate who has waited longest. When there are more candidates than the
computer can keep up with, everyone is checked less often instead of lagging behind.

The checks themselves are the ones from live_proctor.py.
"""
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from live_proctor import (CALIBRATION_SECONDS, GRACE_SECONDS, SMOOTH_SECONDS, Calibration,
                          looking_away, median_of)

MIN_DURATION = 1.0          # seconds a condition must last to be a violation
GAP_SECONDS = 10            # without a frame for this long, monitoring counts as interrupted
FORCE_CALIBRATION = 40      # if frames are too sparse to calibrate normally, use what there is
CLIP_BEFORE, CLIP_AFTER = 3, 12     # seconds of video kept around the start of a violation
CLIP_FPS = 4
CLIP_WIDTH = 480            # encoding larger clips takes several times longer
NOISE_FACTOR = 4            # ~12 dB above the background noise, as in live_proctor.MicMonitor
MIN_NOISE_FLOOR = 0.0015    # loudness is from 0 to 1
INTERRUPTED = 'Monitoring interrupted'


class Tracker:
    """
    Turns per-frame conditions into violations, by the same rules as
    live_proctor.ViolationLog: one starts once its condition has held for
    MIN_DURATION and ends once it has been gone for GRACE_SECONDS.
    """

    def __init__(self, immediate=()):
        self.immediate = set(immediate)
        self.seen = {}  # name -> [since, last_seen, active]

    def update(self, present, t):
        """Returns [('start' or 'end', name, time)]"""
        changes = []
        for name in set(self.seen) | present:
            entry = self.seen.setdefault(name, [t, t, False])
            if name in present:
                entry[1] = t
                if not entry[2] and t - entry[0] >= (0 if name in self.immediate else MIN_DURATION):
                    entry[2] = True
                    changes.append(('start', name, entry[0]))
            elif t - entry[1] >= GRACE_SECONDS:
                if entry[2]:
                    changes.append(('end', name, entry[1]))
                del self.seen[name]
        return changes

    def finish(self):
        changes = [('end', name, e[1]) for name, e in self.seen.items() if e[2]]
        self.seen = {}
        return changes

    def active(self):
        return sorted(name for name, e in list(self.seen.items()) if e[2])


class Session:
    """Monitoring state of one attempt. process() is only called by the face thread."""

    def __init__(self, attempt_id, vision, sink):
        self.id, self.vision, self.sink = attempt_id, vision, sink
        self.lock = threading.RLock()
        self.recording = False          # violations only count once the exam has started
        self.closed = False
        self.pending = None             # (time, jpeg, image, loudness) for the face thread
        self.object_frame = None        # the same for the object thread
        self.latest = None              # newest jpeg, for the dashboard
        self.last_seen = time.time()
        self.interrupted = True         # one may still be open from before a restart
        self.calibration = Calibration()
        self.calibration_start = None
        self.samples = deque(maxlen=8)
        self.recent = deque()           # (time, measurements) over the last SMOOTH_SECONDS
        self.audio_start, self.audio_levels, self.noise_floor = None, [], None
        self.crowded_runs, self.phone = 0, False
        self.tracker = Tracker(immediate=['Phone detected'])
        self.open_events = {}           # name -> event id
        self.frames = deque()           # (time, jpeg) kept for clips
        self.clips = []                 # [event id, start, end or None]
        self.face_visible = False
        self.analysed = self.object_runs = 0

    @property
    def calibrated(self):
        return self.calibration.baseline is not None

    def start(self):
        with self.lock:
            self.tracker.finish()
            self.recording = True

    def is_loud(self, t, level):
        """Whether it is loud compared with the background noise, which is measured first"""
        if level is None:
            return False
        if self.audio_start is None:
            self.audio_start = t
        if self.noise_floor is None:
            self.audio_levels.append(level)
            if t - self.audio_start >= CALIBRATION_SECONDS:
                self.noise_floor = max(float(np.median(self.audio_levels)), MIN_NOISE_FLOOR)
            return False
        return level > self.noise_floor * NOISE_FACTOR

    def calibrate(self, t, m):
        if self.calibration_start is None:
            self.calibration_start = t
        t -= self.calibration_start
        self.samples.append(m)
        self.calibration.add(t, m)
        if not self.calibrated and t >= FORCE_CALIBRATION and len(self.samples) >= 5:
            self.calibration._finish(list(self.samples))

    def process(self, frame):
        t, jpeg, img, level = frame
        faces = self.vision.faces(img)
        self.face_visible = bool(faces)
        present = set()
        if self.is_loud(t, level):
            present.add('Speech / noise detected')
        if faces:
            _, marks = faces[0]
            m = self.vision.measure(img, marks)
            if not self.calibrated:
                self.calibrate(t, m)
            else:
                self.recent.append((t, m))
                while self.recent[0][0] < t - SMOOTH_SECONDS:
                    self.recent.popleft()
                samples = [s for _, s in self.recent]
                smoothed = {k: median_of(samples, k) for k in ('head_x', 'head_y', 'eye_h', 'eye_v')}
                present |= looking_away(smoothed, marks, self.calibration.baseline)
        else:
            self.recent.clear()
            present.add('No face visible')
        if len(faces) > 1 or self.crowded_runs >= 2:
            present.add('Multiple people')
        if self.phone:
            present.add('Phone detected')

        with self.lock:
            self.analysed += 1
            if self.closed or not self.recording:
                return
            self.frames.append((t, jpeg))
            while self.frames[0][0] < t - CLIP_BEFORE - CLIP_AFTER - 5:
                self.frames.popleft()
            self.apply(self.tracker.update(present, t), jpeg)
            self.finish_clips(t)

    def detect_objects(self, frame):
        people, phone = self.vision.objects(frame[2])
        # two detections in a row, as a single one can be a fluke
        self.crowded_runs = self.crowded_runs + 1 if people > 1 else 0
        self.phone = phone
        self.object_runs += 1

    def apply(self, changes, jpeg=None):
        for change, name, t in changes:
            if change == 'start':
                event = self.sink.open_event(self.id, name, t, jpeg)
                self.open_events[name] = event
                self.clips.append([event, t, None])
            else:
                event = self.open_events.pop(name)
                self.sink.close_event(event, t)
                for clip in self.clips:
                    if clip[0] == event:
                        clip[2] = t

    def finish_clips(self, now, force=False):
        """Save the clips of violations that ended a moment ago or have reached the maximum length"""
        for clip in list(self.clips):
            event, start, end = clip
            until = min(start + CLIP_AFTER, (now if end is None else end) + 1)
            if force or now >= until and (end is not None or now >= start + CLIP_AFTER):
                self.clips.remove(clip)
                self.sink.save_clip(self.id, event, [
                    f for f in self.frames if start - CLIP_BEFORE <= f[0] <= until])

    def _finish(self):
        self.apply(self.tracker.finish())
        self.finish_clips(time.time(), force=True)

    def interrupt(self):
        """Called when frames stop arriving"""
        with self.lock:
            if not self.closed:
                self._finish()
                self.crowded_runs, self.phone = 0, False
                self.interrupted = True

    def close(self):
        with self.lock:
            if not self.closed:
                self._finish()
                self.closed = True


class Hub:
    """All sessions, and the threads that analyse their frames."""

    def __init__(self, vision, sink):
        self.vision, self.sink = vision, sink
        self.sessions = {}
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.ready = {'pending': threading.Event(), 'object_frame': threading.Event()}
        self.threads = [threading.Thread(target=self._loop, args=args, daemon=True)
                        for args in (('pending', Session.process), ('object_frame', Session.detect_objects))]
        for thread in self.threads:
            thread.start()

    def get(self, attempt_id):
        return self.sessions.get(attempt_id)

    def open(self, attempt_id):
        with self.lock:
            if attempt_id not in self.sessions:
                self.sessions[attempt_id] = Session(attempt_id, self.vision, self.sink)
            return self.sessions[attempt_id]

    def close(self, attempt_id):
        with self.lock:
            session = self.sessions.pop(attempt_id, None)
        if session:
            session.close()

    def submit(self, session, jpeg, img, level):
        now = time.time()
        session.last_seen, session.latest = now, jpeg
        if session.interrupted:
            session.interrupted = False
            self.sink.close_kind(session.id, INTERRUPTED, now)
        session.pending = session.object_frame = (now, jpeg, img, level)
        for event in self.ready.values():
            event.set()

    def _loop(self, slot, handle):
        ready = self.ready[slot]
        served = {}     # attempt id -> when it last had a turn
        while not self.stopping.is_set():
            if not ready.wait(0.5):
                continue
            ready.clear()
            while not self.stopping.is_set():
                waiting = [s for s in list(self.sessions.values()) if getattr(s, slot) is not None]
                if not waiting:
                    break
                session = min(waiting, key=lambda s: served.get(s.id, 0))
                served[session.id] = time.monotonic()
                frame = getattr(session, slot)
                setattr(session, slot, None)
                try:
                    handle(session, frame)
                except Exception:   # one bad frame mustn't stop everyone's monitoring
                    traceback.print_exc()

    def stop(self):
        self.stopping.set()
        for event in self.ready.values():
            event.set()
        for thread in self.threads:
            thread.join(10)
        for attempt_id in list(self.sessions):
            self.close(attempt_id)


class Evidence:
    """Where the engine sends violations: rows in the database, snapshots and clips on disk."""

    def __init__(self, db, folder):
        self.db, self.folder = db, folder
        self.pool = ThreadPoolExecutor(1)

    def path(self, attempt_id, name):
        folder = self.folder / str(int(attempt_id))
        folder.mkdir(parents=True, exist_ok=True)
        return folder / name

    def open_event(self, attempt_id, kind, start, jpeg=None):
        event, _ = self.db.run('INSERT INTO events (attempt_id, kind, start) VALUES (?, ?, ?)',
                               attempt_id, kind, start)
        if jpeg:
            name = f'event{event}.jpg'
            self.path(attempt_id, name).write_bytes(jpeg)
            self.db.run('UPDATE events SET snapshot = ? WHERE id = ?', name, event)
        return event

    def close_event(self, event, end):
        self.db.run('UPDATE events SET end = MAX(start, ?) WHERE id = ? AND end IS NULL', end, event)

    def close_kind(self, attempt_id, kind, end):
        self.db.run('UPDATE events SET end = MAX(start, ?) WHERE attempt_id = ? AND kind = ? '
                    'AND end IS NULL', end, attempt_id, kind)

    def save_clip(self, attempt_id, event, frames):
        if len(frames) >= 2:
            self.pool.submit(self._write_clip, attempt_id, event, frames)

    def _write_clip(self, attempt_id, event, frames):
        try:
            images = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for _, j in frames]
            h, w = images[0].shape[:2]
            w, h = CLIP_WIDTH, round(h * CLIP_WIDTH / w / 2) * 2     # the encoder needs even sizes
            name = f'event{event}.webm'
            video = cv2.VideoWriter(str(self.path(attempt_id, name)),
                                    cv2.VideoWriter_fourcc(*'VP80'), CLIP_FPS, (w, h))
            if not video.isOpened():
                return
            # frames arrive unevenly, so show the latest one at a constant rate
            i, t0, t1 = 0, frames[0][0], frames[-1][0]
            for n in range(int((t1 - t0) * CLIP_FPS) + 1):
                while i + 1 < len(frames) and frames[i + 1][0] <= t0 + n / CLIP_FPS:
                    i += 1
                video.write(cv2.resize(images[i], (w, h)))
            video.release()
            self.db.run('UPDATE events SET clip = ? WHERE id = ?', name, event)
        except Exception:
            traceback.print_exc()
