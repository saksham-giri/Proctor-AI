"""
The tests replace the detection models with a fake, so they run in seconds and
don't need the YOLO weights. The rules for calibration and violations are the real ones.
"""
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
for name in ('face_landmarks', 'person_and_phone', 'face_spoofing'):   # these load TensorFlow or models
    sys.modules[name] = MagicMock()

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from invigilo import auth
from invigilo.app import create_app, create_user

auth._SCRYPT['n'] = 2     # hashing passwords is slow on purpose
auth._DUMMY = auth.hash_password('')

PASSWORD = 'correct horse'


class FakeVision:
    """Sees whatever the test tells it to"""

    def __init__(self):
        self.people, self.phone, self.head_x, self.face_count = 1, False, 0.5, 1

    def faces(self, img):
        return [((200, 100, 400, 300), np.zeros((68, 2), np.uint))] * self.face_count

    def measure(self, img, marks):
        return {'head_x': self.head_x, 'head_y': 0.4, 'eye_h': 0.5, 'eye_v': 0.5,
                'outer': [0] * 5, 'inner': [0] * 3}

    def objects(self, img):
        return self.people, self.phone


@pytest.fixture
def vision():
    return FakeVision()


@pytest.fixture
def jpeg():
    return cv2.imencode('.jpg', np.full((480, 640, 3), 90, np.uint8))[1].tobytes()


class Platform:
    """The running app, with a signed-in client for each of its users"""

    def __init__(self, app):
        self.app, self.db, self.hub = app, app.state.db, app.state.hub
        self.ids = {}
        for name, role in (('admin', 'admin'), ('proctor', 'proctor'), ('ann', 'candidate'), ('bob', 'candidate')):
            self.ids[name] = create_user(self.db, f'{name}@test.local', name.title(), role, PASSWORD)
            client = TestClient(app)
            assert client.post('/api/login', json={'email': f'{name}@test.local', 'password': PASSWORD}).status_code == 200
            setattr(self, name, client)

    def exam(self, **changes):
        body = {'title': 'Test', 'duration_min': 30, 'published': True, 'candidates': [self.ids['ann']],
                'questions': [{'kind': 'choice', 'prompt': '1+1?', 'options': ['1', '2'], 'correct': 1, 'points': 2},
                              {'kind': 'text', 'prompt': 'Why?', 'points': 5}], **changes}
        response = self.admin.post('/api/exams', json=body)
        assert response.status_code == 200, response.text
        return response.json()['id']

    def attempt(self, exam_id, client=None):
        response = (client or self.ann).post(f'/api/my/exams/{exam_id}/attempt', json={'consent': True})
        assert response.status_code == 200, response.text
        return response.json()['id']

    def started(self, exam_id=None):
        """An attempt in progress, with the calibration skipped"""
        attempt = self.attempt(exam_id or self.exam())
        session = self.hub.open(attempt)
        session.calibration.baseline = {'head_x': 0.5, 'head_y': 0.4, 'eye_h': 0.5, 'eye_v': 0.5,
                                        'outer': [0] * 5, 'inner': [0] * 3}
        response = self.ann.post(f'/api/attempts/{attempt}/start')
        assert response.status_code == 200, response.text
        return attempt


@pytest.fixture
def platform(tmp_path, vision):
    app = create_app(tmp_path, vision)
    with TestClient(app):   # runs the start and stop of the server
        yield Platform(app)
