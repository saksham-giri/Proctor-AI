"""
Live proctoring: runs every vision check on each webcam frame, listens to the
microphone, and logs each violation with when it started and how long it lasted.

    python live_proctor.py                     # webcam 0
    python live_proctor.py --camera 1          # another webcam
    python live_proctor.py --video exam.mp4    # replay a recording instead
    python live_proctor.py --help              # all options

The session starts with calibration: the candidate should sit normally, look at
the screen with their mouth closed and hold still while the room is quiet. Looking
away is then measured against that. Press q to end the session.
"""
import argparse
import csv
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from eye_tracker import iris_position, face_model, landmark_model
from face_detector import find_faces
from face_landmarks import detect_marks
from face_spoofing import spoof_probability
from head_pose_estimation import head_offsets
from mouth_opening_detector import mouth_distances, is_mouth_open
from person_and_phone import yolo_predict

CALIBRATION_SECONDS = 3     # calibration takes at least this long
STEADY_SECONDS = 2          # and waits until the head has been steady for this long
STEADY_SPREAD = 0.015       # i.e. the standard deviation of head_offsets stays below this
CALIBRATION_TIMEOUT = 15    # after which the steadiest stretch so far is used
SMOOTH_SECONDS = 0.4        # head and eye measurements are a median over this long
GRACE_SECONDS = 0.5         # a violation only ends after it has been gone this long

# How far from the calibrated position counts as looking away, in head_offsets and
# iris_position units. Tuned on a webcam recording of someone following prompts to
# look and turn in each direction.
HEAD_TURN = 0.12
HEAD_DOWN = 0.08
HEAD_UP = 0.07
EYES_SIDEWAYS = 0.10
EYES_DOWN = 0.18
EYES_UP = 0.15

SPOOF_THRESHOLD = 0.7   # as in face_spoofing.py
SPOOF_FRAMES = 15       # spoof probability is averaged over this many frames
PERSON, PHONE = 0, 67   # COCO class ids
FONT = cv2.FONT_HERSHEY_SIMPLEX


def fmt(seconds):
    """Format a session offset as mm:ss"""
    return '{:02d}:{:02d}'.format(*divmod(int(seconds), 60))


def measure(img, marks):
    """Head, eye and mouth measurements of a face. Must be called before drawing on img."""
    head_x, head_y = head_offsets(marks)
    iris = iris_position(img, marks)
    outer, inner = mouth_distances(marks)
    return {'head_x': head_x, 'head_y': head_y,
            'eye_h': iris[0] if iris else None, 'eye_v': iris[1] if iris else None,
            'outer': outer, 'inner': inner}


def median_of(samples, key):
    values = [m[key] for m in samples if m[key] is not None]
    return float(np.median(values)) if values else None


class Calibration:
    """
    Records how the candidate's head, eyes and mouth look when they sit normally
    facing the screen. Waits until the head has been steady for STEADY_SECONDS,
    so that settling in at the start doesn't end up in the baseline.
    """

    def __init__(self):
        self.recent = deque()   # (t, measurements)
        self.steadiest = None   # (spread, measurements), used after CALIBRATION_TIMEOUT
        self.baseline = None

    def add(self, t, m):
        self.recent.append((t, m))
        while self.recent[0][0] < t - STEADY_SECONDS:
            self.recent.popleft()
        if t < CALIBRATION_SECONDS or len(self.recent) < 5 or \
                self.recent[-1][0] - self.recent[0][0] < 0.9 * STEADY_SECONDS:
            return
        window = [m for _, m in self.recent]
        spread = max(np.std([m['head_x'] for m in window]), np.std([m['head_y'] for m in window]))
        if self.steadiest is None or spread < self.steadiest[0]:
            self.steadiest = (spread, window)
        if spread <= STEADY_SPREAD:
            self._finish(window)
        elif t >= CALIBRATION_TIMEOUT:
            print('Could not get a steady calibration, using the steadiest '
                  f'{STEADY_SECONDS}s so far; looking away may be detected less accurately')
            self._finish(self.steadiest[1])

    def _finish(self, window):
        self.baseline = {k: median_of(window, k) for k in ('head_x', 'head_y', 'eye_h', 'eye_v')}
        self.baseline['outer'] = list(np.mean([m['outer'] for m in window], axis=0))
        self.baseline['inner'] = list(np.mean([m['inner'] for m in window], axis=0))


def looking_away(smoothed, marks, base):
    """Ways the candidate is looking away from the screen, compared with their calibration"""
    def offset(key):
        if smoothed[key] is None or base[key] is None:
            return 0
        return smoothed[key] - base[key]

    found = set()
    if offset('head_x') > HEAD_TURN:
        found.add('Head turned left')
    elif offset('head_x') < -HEAD_TURN:
        found.add('Head turned right')
    if offset('head_y') > HEAD_DOWN:
        found.add('Head down')
    elif offset('head_y') < -HEAD_UP:
        found.add('Head up')
    if found:
        # with the head turned, the eye and mouth measurements are unreliable
        return found

    if offset('eye_h') > EYES_SIDEWAYS:
        found.add('Looking left')
    elif offset('eye_h') < -EYES_SIDEWAYS:
        found.add('Looking right')
    if offset('eye_v') > EYES_DOWN:
        found.add('Looking down')
    elif offset('eye_v') < -EYES_UP:
        found.add('Looking up')
    if is_mouth_open(marks, base['outer'], base['inner']):
        found.add('Mouth open')
    return found


class ViolationLog:
    """
    Turns per-frame conditions into violations. A violation starts once its
    condition has held for min_duration seconds and ends once it has been gone
    for GRACE_SECONDS. Finished violations are appended to a CSV file.
    """

    def __init__(self, path, min_duration, immediate=()):
        self.min_duration = min_duration
        self.immediate = set(immediate)
        self.trackers = {}  # name -> [since, last_seen, active]
        self.events = []
        self.file = open(path, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['violation', 'start', 'end', 'duration_s'])
        self.file.flush()

    def update(self, present, t):
        for name in set(self.trackers) | present:
            tracker = self.trackers.setdefault(name, [t, t, False])
            if name in present:
                tracker[1] = t
                min_duration = 0 if name in self.immediate else self.min_duration
                if not tracker[2] and t - tracker[0] >= min_duration:
                    tracker[2] = True
                    print(f'[{fmt(tracker[0])}] {name}')
            elif t - tracker[1] >= GRACE_SECONDS:
                if tracker[2]:
                    self._record(name, tracker[0], tracker[1])
                del self.trackers[name]

    def active(self):
        return [name for name, (_, _, active) in self.trackers.items() if active]

    def close(self):
        for name, (since, last_seen, active) in self.trackers.items():
            if active:
                self._record(name, since, last_seen)
        self.trackers = {}
        self.file.close()

    def _record(self, name, start, end):
        self.events.append((name, start, end))
        self.writer.writerow([name, fmt(start), fmt(end), f'{end - start:.1f}'])
        self.file.flush()


class ObjectDetector(threading.Thread):
    """Runs YOLOv3 on the most recent frame in the background, as it is too slow for every frame."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.new_frame = threading.Event()
        self.frame = None
        self.result = None  # (number of people, phone seen, [(class, box)])
        self.runs = 0
        self.stopped = False

    def submit(self, frame):
        with self.lock:
            self.frame = frame
        self.new_frame.set()

    def run(self):
        while not self.stopped:
            if not self.new_frame.wait(0.1):
                continue
            self.new_frame.clear()
            with self.lock:
                frame = self.frame
            boxes, scores, classes, nums = yolo_predict(frame)
            h, w = frame.shape[:2]
            people, phone, found = 0, False, []
            for i in range(int(nums[0])):
                cls = int(classes[0][i])
                if cls not in (PERSON, PHONE):
                    continue
                box = (np.array(boxes[0][i]) * [w, h, w, h]).astype(int)
                found.append((cls, box))
                people += cls == PERSON
                phone |= cls == PHONE
            self.result = (people, phone, found)
            self.runs += 1


class MicMonitor(threading.Thread):
    """
    Flags sound well above the room's background noise, which is measured
    during the first CALIBRATION_SECONDS.
    """
    RATE = 16000
    CHUNK = 1024
    LOUDNESS_FACTOR = 4     # ~12 dB above the background noise
    MIN_NOISE_FLOOR = 50    # so a very quiet room doesn't flag every small sound
    HOLD_SECONDS = 0.3      # bridge the short gaps between words

    def __init__(self):
        super().__init__(daemon=True)
        self.noise_floor = None
        self.last_loud = 0
        self.error = None
        self.stopped = False

    @property
    def loud(self):
        return time.monotonic() - self.last_loud < self.HOLD_SECONDS

    def run(self):
        try:
            import pyaudio
            audio = pyaudio.PyAudio()
            stream = audio.open(format=pyaudio.paInt16, channels=1, rate=self.RATE,
                                input=True, frames_per_buffer=self.CHUNK)
        except Exception as e:
            self.error = str(e)
            print(f'Microphone unavailable, audio checks are off: {e}')
            return

        levels = []
        start = time.monotonic()
        while not self.stopped:
            data = stream.read(self.CHUNK, exception_on_overflow=False)
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(samples ** 2)))
            if self.noise_floor is None:
                levels.append(rms)
                if time.monotonic() - start >= CALIBRATION_SECONDS:
                    self.noise_floor = max(float(np.median(levels)), self.MIN_NOISE_FLOOR)
            elif rms > self.noise_floor * self.LOUDNESS_FACTOR:
                self.last_loud = time.monotonic()
        stream.stop_stream()
        stream.close()
        audio.terminate()


def draw_status(img, t, calibrating, active, n_events, mic):
    """Draw the session status bar at the top of the frame"""
    if calibrating:
        header, color = 'Calibrating: look at the screen, hold still', (0, 255, 255)
    elif active:
        header, color = f'{len(active)} violation(s)', (0, 0, 255)
    else:
        header, color = 'All clear', (0, 255, 0)
    mic_state = 'mic off' if mic is None or mic.error else 'mic on'
    lines = [(f'{fmt(t)}  {header}', color)]
    lines += [(f'  {name}', (0, 0, 255)) for name in sorted(active)]
    lines.append((f'{n_events} logged | {mic_state} | q to quit', (255, 255, 255)))

    height = 12 + 24 * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    for i, (text, color) in enumerate(lines):
        cv2.putText(img, text, (10, 26 + 24 * i), FONT, 0.6, color, 1, cv2.LINE_AA)


def parse_args():
    parser = argparse.ArgumentParser(description='Live proctoring from a webcam and microphone.')
    parser.add_argument('--camera', type=int, default=0, help='webcam index (default 0)')
    parser.add_argument('--video', help='analyse a video file instead of the webcam (audio is off)')
    parser.add_argument('--no-audio', action='store_true', help='do not monitor the microphone')
    parser.add_argument('--spoof', action='store_true',
                        help='also flag faces that look like a photo or screen (the model is not very accurate)')
    parser.add_argument('--no-window', action='store_true', help='do not show the video window (stop with Ctrl+C)')
    parser.add_argument('--min-duration', type=float, default=1.0,
                        help='seconds a condition must last before it is logged (default 1.0)')
    parser.add_argument('--log-dir', default='proctoring_logs', help='where to write the CSV log')
    return parser.parse_args()


def main():
    args = parse_args()
    webcam = args.video is None
    cap = cv2.VideoCapture(args.camera if webcam else args.video)
    ret, frame = cap.read()
    if not ret:
        sys.exit(f'Could not read from {"camera " + str(args.camera) if webcam else args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    os.makedirs(args.log_dir, exist_ok=True)
    log_path = os.path.join(args.log_dir, datetime.now().strftime('session_%Y%m%d_%H%M%S.csv'))
    log = ViolationLog(log_path, args.min_duration, immediate=['Phone detected'])

    detector = ObjectDetector()
    detector.start()
    mic = None
    if webcam and not args.no_audio:
        mic = MicMonitor()
        mic.start()

    print(f'Proctoring started, logging to {log_path}')
    calibration = Calibration()
    recent = deque()  # (t, measurements) over the last SMOOTH_SECONDS
    spoof_probs = deque(maxlen=SPOOF_FRAMES)
    frame_idx = 0
    t0 = time.monotonic()
    t = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            t = time.monotonic() - t0 if webcam else frame_idx / fps
            detector.submit(frame.copy())

            calibrating = calibration.baseline is None
            faces = find_faces(frame, face_model)
            present = set()
            if faces:
                face = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
                marks = detect_marks(frame, landmark_model, face)
                # before anything is drawn on the frame, as these read its pixels
                m = measure(frame, marks)
                if args.spoof:
                    prob = spoof_probability(frame, face)
                    if prob is not None:
                        spoof_probs.append(prob)
                    if len(spoof_probs) == SPOOF_FRAMES and np.mean(spoof_probs) >= SPOOF_THRESHOLD:
                        present.add('Possible spoof (photo/screen)')

                if calibrating:
                    calibration.add(t, m)
                    if calibration.baseline is not None:
                        print(f'[{fmt(t)}] Calibrated')
                else:
                    recent.append((t, m))
                    while recent[0][0] < t - SMOOTH_SECONDS:
                        recent.popleft()
                    samples = [sample for _, sample in recent]
                    smoothed = {k: median_of(samples, k) for k in ('head_x', 'head_y', 'eye_h', 'eye_v')}
                    present |= looking_away(smoothed, marks, calibration.baseline)
                for f in faces:
                    cv2.rectangle(frame, tuple(f[:2]), tuple(f[2:]), (0, 255, 0), 2)
            else:
                spoof_probs.clear()
                recent.clear()
                present.add('No face visible')

            if detector.result is not None:
                people, phone, found = detector.result
                if phone:
                    present.add('Phone detected')
                if people > 1 or len(faces) > 1:
                    present.add('Multiple people')
                for cls, (x1, y1, x2, y2) in found:
                    color = (0, 0, 255) if cls == PHONE else (255, 128, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, 'phone' if cls == PHONE else 'person', (x1, y2 - 6),
                                FONT, 0.6, color, 2, cv2.LINE_AA)

            # unlike looking away, these don't depend on calibration (the mic calibrates itself)
            if mic is not None and mic.loud:
                present.add('Speech / noise detected')

            log.update(present, t)

            if not args.no_window:
                draw_status(frame, t, calibrating, log.active(), len(log.events), mic)
                cv2.imshow('Live proctoring', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        detector.stopped = True
        if mic is not None:
            mic.stopped = True
        cap.release()
        cv2.destroyAllWindows()
        log.close()

    elapsed = time.monotonic() - t0
    print(f'\nSession ended after {fmt(t)}. {len(log.events)} violation(s) logged to {log_path}')
    print(f'Analysed {frame_idx / elapsed:.1f} frames per second, checked for phones and people '
          f'{detector.runs / elapsed:.1f} times per second')
    totals = {}
    for name, start, end in log.events:
        count, duration = totals.get(name, (0, 0))
        totals[name] = (count + 1, duration + end - start)
    for name, (count, duration) in sorted(totals.items(), key=lambda x: -x[1][1]):
        print(f'  {name:<30} {count:>3}x  {duration:6.1f}s total')


if __name__ == '__main__':
    main()
