import time

import pytest
from fastapi.testclient import TestClient

from invigilo.engine import INTERRUPTED


def wait_for(check, seconds=8):
    end = time.time() + seconds
    while time.time() < end:
        result = check()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError('Timed out')


def stream(platform, attempt, jpeg, seconds, client=None):
    end = time.time() + seconds
    while time.time() < end:
        response = (client or platform.ann).post(f'/api/attempts/{attempt}/frame?level=0.001', content=jpeg)
        assert response.status_code == 200, response.text
        time.sleep(0.1)
    return response.json()


# --- Access ---

def test_login(platform):
    client = TestClient(platform.app)
    assert client.get('/api/me').status_code == 401
    for _ in range(5):
        assert client.post('/api/login', json={'email': 'ann@test.local', 'password': 'wrong'}).status_code == 401
    assert client.post('/api/login', json={'email': 'ann@test.local', 'password': 'correct horse'}).status_code == 429
    assert platform.ann.get('/api/me').json()['role'] == 'candidate'
    platform.ann.post('/api/logout')
    assert platform.ann.get('/api/me').status_code == 401


def test_password_reset_signs_out(platform):
    path = f"/api/users/{platform.ids['ann']}/password"
    assert platform.proctor.put(path, json={'password': 'new password'}).status_code == 403
    assert platform.admin.put(path, json={'password': 'new password'}).status_code == 200
    assert platform.ann.get('/api/me').status_code == 401


def test_other_sites_cannot_act_for_the_user(platform):
    response = platform.admin.post('/api/logout', headers={'Origin': 'http://evil.example'})
    assert response.status_code == 403
    assert platform.admin.get('/api/me').status_code == 200


def test_every_endpoint_needs_the_right_role(platform):
    """Covers endpoints added later too, as it goes through all of them"""
    attempt = platform.started()
    outsider = TestClient(platform.app)
    checked = 0
    for route in platform.app.routes:
        if not route.path.startswith('/api') or route.path in ('/api/login', '/api/logout'):
            continue
        path = route.path.format(attempt_id=attempt, exam_id=1, question_id=1, event_id=1, user_id=1, media='clip') \
            if '{' in route.path else route.path
        method = next(iter(route.methods))
        assert outsider.request(method, path).status_code == 401, path
        candidates_only = '/my/' in path or path.rsplit('/', 1)[-1] in ('frame', 'start', 'paper', 'submit', 'state') \
            or (method == 'PUT' and '/answers/' in path and not path.endswith('mark'))
        if path != '/api/me':
            wrong = platform.admin if candidates_only else platform.bob
            assert wrong.request(method, path).status_code == 403, path
        if candidates_only and '/attempts/' in path:
            assert platform.bob.request(method, path).status_code == 404, path   # someone else's attempt
        checked += 1
    assert checked > 25


# --- Exams ---

@pytest.mark.parametrize('changes', [
    {'questions': [{'kind': 'choice', 'prompt': 'x', 'options': ['a', 'b'], 'correct': 2}]},
    {'questions': [{'kind': 'choice', 'prompt': 'x', 'options': ['a'], 'correct': 0}]},
    {'questions': []}, {'opens_at': 200, 'closes_at': 100}, {'duration_min': 0}])
def test_invalid_exams(platform, changes):
    body = {'title': 'T', 'duration_min': 5, 'published': True,
            'questions': [{'kind': 'text', 'prompt': 'x'}], **changes}
    assert platform.admin.post('/api/exams', json=body).status_code == 422


def test_questions_are_fixed_once_someone_opened_the_exam(platform):
    exam_id = platform.exam()
    body = platform.admin.get(f'/api/exams/{exam_id}').json()
    platform.attempt(exam_id)
    changed = {**body, 'title': 'Renamed', 'candidates': []}
    assert platform.admin.put(f'/api/exams/{exam_id}', json=changed).status_code == 200
    now = platform.admin.get(f'/api/exams/{exam_id}').json()
    assert now['title'] == 'Renamed' and now['candidates'] == [platform.ids['ann']]
    assert [q['id'] for q in now['questions']] == [q['id'] for q in body['questions']]
    changed['questions'] = changed['questions'][:1]
    assert platform.admin.put(f'/api/exams/{exam_id}', json=changed).status_code == 409
    assert len(platform.admin.get(f'/api/exams/{exam_id}').json()['questions']) == 2


def test_who_can_open_an_exam(platform):
    exam_id, url = platform.exam(), '/api/my/exams/{}/attempt'
    assert platform.bob.post(url.format(exam_id), json={'consent': True}).status_code == 404
    assert platform.ann.post(url.format(exam_id), json={'consent': False}).status_code == 422
    for changes, code in (({'published': False}, 404), ({'opens_at': time.time() + 99}, 409),
                          ({'closes_at': time.time() - 1}, 409)):
        assert platform.ann.post(url.format(platform.exam(**changes)), json={'consent': True}).status_code == code


# --- Taking one ---

def test_whole_exam(platform, vision, jpeg):
    exam_id = platform.exam()
    attempt = platform.attempt(exam_id)
    path = f'/api/attempts/{attempt}'
    assert platform.ann.get(f'{path}/paper').status_code == 409
    assert platform.ann.post(f'{path}/start').status_code == 409      # not calibrated
    assert stream(platform, attempt, jpeg, 4)['calibrated']
    assert platform.ann.post(f'{path}/start').status_code == 200
    assert platform.ann.post(f'{path}/start').status_code == 409

    paper = platform.ann.get(f'{path}/paper').json()
    assert 'correct' not in str(paper)
    choice, text = (q['id'] for q in paper['questions'])
    platform.ann.put(f'{path}/answers/{choice}', json={'value': '0'})
    platform.ann.put(f'{path}/answers/{choice}', json={'value': '1'})
    platform.ann.put(f'{path}/answers/{text}', json={'value': '=because'})
    assert [q['answer'] for q in platform.ann.get(f'{path}/paper').json()['questions']] == ['1', '=because']

    vision.phone = True
    stream(platform, attempt, jpeg, 1.5)
    live, = platform.proctor.get('/api/live').json()
    assert live['online'] and [c['kind'] for c in live['current']] == ['Phone detected']
    assert platform.proctor.get(f'{path}/live.jpg').content == jpeg
    platform.proctor.post(f'{path}/messages', json={'body': 'Put it away'})
    state = platform.ann.get(f'{path}/state').json()
    assert state['messages'][0]['body'] == 'Put it away' and 'Phone' not in str(state)

    assert platform.ann.post(f'{path}/submit').status_code == 200
    assert platform.ann.put(f'{path}/answers/{choice}', json={'value': '0'}).status_code == 409
    assert platform.ann.post(f'{path}/frame', content=jpeg).status_code == 409
    assert platform.hub.get(attempt) is None and platform.proctor.get('/api/live').json() == []

    event = wait_for(lambda: [e for e in platform.proctor.get(path).json()['events'] if e['clip']])[0]
    assert event['kind'] == 'Phone detected' and event['end'] >= event['start']
    assert platform.proctor.get(f"/api/events/{event['id']}/snapshot").content == jpeg
    assert platform.proctor.get(f"/api/events/{event['id']}/clip").content[:4] == b'\x1aE\xdf\xa3'   # WebM

    row, = platform.proctor.get(f'/api/exams/{exam_id}/results').json()
    assert (row['marks'], row['total'], row['unmarked'], row['unreviewed']) == (2, 7, 1, 1)
    assert platform.proctor.put(f'{path}/answers/{text}/mark', json={'points': 6}).status_code == 422
    assert platform.proctor.put(f'{path}/answers/{text}/mark', json={'points': 4}).status_code == 200
    platform.proctor.put(f"/api/events/{event['id']}/decision", json={'decision': 'dismissed', 'note': 'calculator'})
    platform.proctor.put(f'{path}/review', json={'outcome': 'clear', 'note': '=1+1'})
    row, = platform.proctor.get(f'/api/exams/{exam_id}/results').json()
    assert (row['marks'], row['unmarked'], row['score'], row['outcome']) == (6, 0, 0, 'clear')
    assert "'=1+1" in platform.proctor.get(f'/api/exams/{exam_id}/results.csv').text

    folder = platform.app.state.db.path.replace('invigilo.db', f'evidence/{attempt}')
    import os
    assert os.listdir(folder)
    assert platform.admin.delete(path).status_code == 200
    assert not os.path.exists(folder) and platform.db.all('SELECT * FROM events') == []
    assert platform.attempt(exam_id)    # can be taken again


def test_time_runs_out(platform):
    attempt = platform.started()
    platform.db.run('UPDATE attempts SET deadline = ? WHERE id = ?', time.time() - 5, attempt)
    assert platform.ann.get(f'/api/attempts/{attempt}/paper').status_code == 409
    platform.app.state.housekeeping()
    row = platform.proctor.get(f'/api/attempts/{attempt}').json()
    assert row['status'] == 'submitted' and row['end_reason'] == 'Time ran out'


def test_exam_ends_when_it_closes(platform):
    closes = time.time() + 60
    attempt = platform.started(platform.exam(closes_at=closes))
    assert platform.proctor.get(f'/api/attempts/{attempt}').json()['deadline'] == closes


def test_proctor_ends_exam(platform):
    attempt = platform.started()
    assert platform.proctor.post(f'/api/attempts/{attempt}/terminate', json={'reason': 'Phone'}).status_code == 200
    state = platform.ann.get(f'/api/attempts/{attempt}/state').json()
    assert state['status'] == 'terminated' and 'Phone' in state['end_reason']


def test_missing_frames_are_flagged_until_they_return(platform, jpeg):
    attempt = platform.started()
    platform.db.run('UPDATE attempts SET started_at = started_at - 60 WHERE id = ?', attempt)
    platform.hub.get(attempt).last_seen -= 60
    platform.hub.get(attempt).interrupted = False
    platform.app.state.housekeeping()
    platform.app.state.housekeeping()
    events = lambda: platform.proctor.get(f'/api/attempts/{attempt}').json()['events']
    assert [(e['kind'], e['end']) for e in events()] == [(INTERRUPTED, None)]
    stream(platform, attempt, jpeg, 0.3)
    assert len(events()) == 1 and events()[0]['end'] - events()[0]['start'] > 50


def test_monitoring_resumes_after_a_server_restart(platform, jpeg):
    attempt = platform.started()
    platform.hub.close(attempt)
    platform.db.run('UPDATE attempts SET started_at = started_at - 60 WHERE id = ?', attempt)
    platform.app.state.housekeeping()
    assert platform.db.one('SELECT kind FROM events WHERE end IS NULL')['kind'] == INTERRUPTED
    stream(platform, attempt, jpeg, 0.3)
    assert platform.hub.get(attempt).recording
    assert not platform.db.one('SELECT kind FROM events WHERE end IS NULL')


def test_bad_frames(platform, jpeg):
    import io
    from PIL import Image
    attempt = platform.started()
    huge = io.BytesIO()
    Image.new('L', (9000, 2000)).save(huge, 'JPEG')
    for data, code in ((b'', 422), (b'not a jpeg', 422), (jpeg[:200], 422), (huge.getvalue(), 422), (b'x' * 700_000, 413)):
        assert platform.ann.post(f'/api/attempts/{attempt}/frame', content=data).status_code == code
