"""
The web server: logins, exams, attempts, live monitoring and review.

Endpoints under /api are grouped by who may use them: anyone signed in, candidates
(only for their own attempts), staff (admins and proctors) and admins.
"""
import csv
import io
import json
import shutil
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import LOGIN_HOURS, Auth, hash_password
from .db import Database
from .engine import GAP_SECONDS, INTERRUPTED, Evidence, Hub
from .reports import SEVERITY, attention_score, severity, summarise
from .vision import decode_jpeg

STATIC = Path(__file__).parent / 'static'
COOKIE = 'invigilo'
MAX_FRAME_BYTES = 600_000
ANSWER_GRACE = 2    # seconds an answer may arrive after the deadline
IDLE_SECONDS = 60   # a candidate who hasn't started is forgotten after this long without frames


class Login(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


class NewUser(BaseModel):
    email: str = Field(max_length=200, pattern=r'^[^@\s]+@[^@\s]+$')
    name: str = Field(min_length=1, max_length=100)
    role: Literal['admin', 'proctor', 'candidate']
    password: str = Field(min_length=8, max_length=200)


class NewPassword(BaseModel):
    password: str = Field(min_length=8, max_length=200)


class Question(BaseModel):
    kind: Literal['choice', 'text']
    prompt: str = Field(min_length=1, max_length=5000)
    options: List[str] = Field(default=[], max_length=10)
    correct: Optional[int] = None
    points: float = Field(default=1, gt=0, le=1000)


class Exam(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    instructions: str = Field(default='', max_length=5000)
    duration_min: int = Field(ge=1, le=600)
    opens_at: Optional[float] = None
    closes_at: Optional[float] = None
    published: bool = False
    questions: List[Question] = Field(default=[], max_length=300)
    candidates: List[int] = []


class Consent(BaseModel):
    consent: bool


class Answer(BaseModel):
    value: str = Field(max_length=20000)


class Message(BaseModel):
    body: str = Field(min_length=1, max_length=500)


class Reason(BaseModel):
    reason: str = Field(min_length=1, max_length=500)


class Decision(BaseModel):
    decision: Optional[Literal['confirmed', 'dismissed']] = None
    note: str = Field(default='', max_length=2000)


class Review(BaseModel):
    outcome: Literal['clear', 'concern']
    note: str = Field(default='', max_length=5000)


class Mark(BaseModel):
    points: float = Field(ge=0)


def create_app(data_dir, vision):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(data_dir / 'invigilo.db')
    auth = Auth(db)
    evidence = Evidence(db, data_dir / 'evidence')
    hub = Hub(vision, evidence)
    stopping = threading.Event()

    # --- Attempts ---

    def attempt_row(attempt_id):
        row = db.one('SELECT a.*, e.title, u.name, u.email FROM attempts a JOIN exams e ON e.id = a.exam_id '
                     'JOIN users u ON u.id = a.user_id WHERE a.id = ?', attempt_id)
        if not row:
            raise HTTPException(404, 'No such attempt')
        return row

    def finish(attempt_id, status, reason):
        """End an active attempt and mark its multiple choice answers. False if it wasn't active."""
        now = time.time()
        with db.connect() as conn:
            changed = conn.execute(
                "UPDATE attempts SET status = ?, end_reason = ?, ended_at = MIN(?, deadline) "
                "WHERE id = ? AND status = 'active'", (status, reason, now, attempt_id)).rowcount
            if not changed:
                return False
            conn.execute(
                "UPDATE answers SET points = (SELECT CASE WHEN answers.value = CAST(q.correct AS TEXT) "
                "THEN q.points ELSE 0 END FROM questions q WHERE q.id = answers.question_id) "
                "WHERE attempt_id = ? AND question_id IN (SELECT id FROM questions WHERE kind = 'choice')",
                (attempt_id,))
        hub.close(attempt_id)
        db.run('UPDATE events SET end = MAX(start, ?) WHERE attempt_id = ? AND end IS NULL', now, attempt_id)
        return True

    def housekeeping():
        """Submit attempts whose time is up, and notice when monitoring stops"""
        now = time.time()
        for a in db.all("SELECT id, started_at, deadline FROM attempts WHERE status = 'active'"):
            if now > a['deadline'] + ANSWER_GRACE:
                finish(a['id'], 'submitted', 'Time ran out')
                continue
            session = hub.get(a['id'])
            last_seen = max(session.last_seen if session else 0, a['started_at'])
            if now - last_seen > GAP_SECONDS and (session is None or not session.interrupted):
                if session:
                    session.interrupt()
                if not db.one('SELECT id FROM events WHERE attempt_id = ? AND kind = ? AND end IS NULL',
                              a['id'], INTERRUPTED):
                    evidence.open_event(a['id'], INTERRUPTED, last_seen)
        for session in list(hub.sessions.values()):
            if not session.recording and now - session.last_seen > IDLE_SECONDS:
                hub.close(session.id)

    def housekeeper():
        while not stopping.wait(1):
            try:
                housekeeping()
            except Exception:
                traceback.print_exc()

    @asynccontextmanager
    async def lifespan(app):
        # events that were open when the server last stopped
        db.run('UPDATE events SET end = start WHERE end IS NULL')
        thread = threading.Thread(target=housekeeper, daemon=True)
        thread.start()
        yield
        stopping.set()
        await run_in_threadpool(thread.join, 10)
        await run_in_threadpool(hub.stop)
        await run_in_threadpool(evidence.pool.shutdown)

    app = FastAPI(title='Invigilo', lifespan=lifespan)
    app.state.db, app.state.hub, app.state.housekeeping = db, hub, housekeeping

    @app.middleware('http')
    async def protect(request: Request, call_next):
        # other sites mustn't be able to act as whoever is signed in
        origin = request.headers.get('origin')
        if request.method not in ('GET', 'HEAD') and origin and \
                urlparse(origin).netloc != request.headers.get('host'):
            return JSONResponse({'detail': 'Cross-site request refused'}, 403)
        response = await call_next(request)
        if not request.url.path.startswith(('/docs', '/openapi')):
            response.headers['Content-Security-Policy'] = \
                "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'"
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'
        # evidence and exam papers shouldn't be left in the browser's cache
        response.headers['Cache-Control'] = \
            'no-store' if request.url.path.startswith('/api') else 'no-cache'
        return response

    # --- Who is asking ---

    def signed_in(request: Request):
        user = auth.user(request.cookies.get(COOKIE))
        if not user:
            raise HTTPException(401, 'Please sign in')
        return user

    def staff(user=Depends(signed_in)):
        if user['role'] not in ('admin', 'proctor'):
            raise HTTPException(403, 'Only for proctors and admins')
        return user

    def admin(user=Depends(signed_in)):
        if user['role'] != 'admin':
            raise HTTPException(403, 'Only for admins')
        return user

    def candidate(user=Depends(signed_in)):
        if user['role'] != 'candidate':
            raise HTTPException(403, 'Only for candidates')
        return user

    def own_attempt(attempt_id: int, user=Depends(candidate)):
        row = attempt_row(attempt_id)
        if row['user_id'] != user['id']:
            raise HTTPException(404, 'No such attempt')
        return row

    def active_attempt(attempt=Depends(own_attempt)):
        if attempt['status'] != 'active' or time.time() > attempt['deadline'] + ANSWER_GRACE:
            raise HTTPException(409, 'This exam is not in progress')
        return attempt

    # --- Logins and users ---

    @app.post('/api/login')
    def login(body: Login, request: Request, response: Response):
        try:
            token = auth.login(body.email.strip(), body.password, request.client.host if request.client else '')
        except TimeoutError:
            raise HTTPException(429, 'Too many failed attempts. Try again in 5 minutes.')
        if not token:
            raise HTTPException(401, 'Wrong email or password')
        response.set_cookie(COOKIE, token, max_age=LOGIN_HOURS * 3600, httponly=True, samesite='strict',
                            secure=request.url.scheme == 'https')
        return auth.user(token)

    @app.post('/api/logout')
    def logout(request: Request, response: Response):
        auth.logout(request.cookies.get(COOKIE, ''))
        response.delete_cookie(COOKIE)
        return {}

    @app.get('/api/me')
    def me(user=Depends(signed_in)):
        return user

    @app.get('/api/users')
    def users(_=Depends(admin)):
        return db.all('SELECT id, email, name, role FROM users ORDER BY role, name')

    @app.post('/api/users')
    def add_user(body: NewUser, _=Depends(admin)):
        if db.one('SELECT id FROM users WHERE email = ?', body.email.lower()):
            raise HTTPException(409, 'There is already an account with this email')
        return {'id': create_user(db, body.email, body.name, body.role, body.password)}

    @app.put('/api/users/{user_id}/password')
    def reset_password(user_id: int, body: NewPassword, _=Depends(admin)):
        if not db.one('SELECT id FROM users WHERE id = ?', user_id):
            raise HTTPException(404, 'No such user')
        auth.set_password(user_id, body.password)
        return {}

    # --- Exams ---

    @app.get('/api/exams')
    def exams(_=Depends(staff)):
        return db.all('SELECT e.*, (SELECT COUNT(*) FROM questions WHERE exam_id = e.id) questions, '
                      '(SELECT COUNT(*) FROM enrolments WHERE exam_id = e.id) candidates, '
                      '(SELECT COUNT(*) FROM attempts WHERE exam_id = e.id) attempts '
                      'FROM exams e ORDER BY e.created_at DESC')

    def questions_of(exam_id):
        rows = db.all('SELECT * FROM questions WHERE exam_id = ? ORDER BY position', exam_id)
        return [{**r, 'options': json.loads(r['options'])} for r in rows]

    @app.get('/api/exams/{exam_id}')
    def exam(exam_id: int, _=Depends(staff)):
        row = db.one('SELECT * FROM exams WHERE id = ?', exam_id)
        if not row:
            raise HTTPException(404, 'No such exam')
        enrolled = db.all('SELECT user_id FROM enrolments WHERE exam_id = ?', exam_id)
        return {**row, 'questions': questions_of(exam_id), 'candidates': [e['user_id'] for e in enrolled],
                'attempts': db.one('SELECT COUNT(*) n FROM attempts WHERE exam_id = ?', exam_id)['n']}

    def save_exam(exam_id, body):
        for n, q in enumerate(body.questions, 1):
            if q.kind == 'choice' and (len(q.options) < 2 or not all(o.strip() for o in q.options)
                                       or q.correct is None or not 0 <= q.correct < len(q.options)):
                raise HTTPException(422, f'Question {n} needs at least two options, with the correct one chosen')
        if body.opens_at and body.closes_at and body.closes_at <= body.opens_at:
            raise HTTPException(422, 'The exam must close after it opens')
        if body.published and not body.questions:
            raise HTTPException(422, 'Add a question before publishing the exam')
        fields = (body.title, body.instructions, body.duration_min, body.opens_at, body.closes_at,
                  body.published)
        questions = [(q.kind, q.prompt, json.dumps(q.options if q.kind == 'choice' else []),
                      q.correct if q.kind == 'choice' else None, q.points) for q in body.questions]
        with db.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')     # so that nobody starts the exam while it changes
            if exam_id is None:
                exam_id = conn.execute(
                    'INSERT INTO exams (title, instructions, duration_min, opens_at, closes_at, published, '
                    'created_at) VALUES (?, ?, ?, ?, ?, ?, ?)', (*fields, time.time())).lastrowid
            elif not conn.execute('UPDATE exams SET title = ?, instructions = ?, duration_min = ?, '
                                  'opens_at = ?, closes_at = ?, published = ? WHERE id = ?',
                                  (*fields, exam_id)).rowcount:
                raise HTTPException(404, 'No such exam')
            old = [tuple(r) for r in conn.execute(
                'SELECT kind, prompt, options, correct, points FROM questions WHERE exam_id = ? '
                'ORDER BY position', (exam_id,))]
            taken_by = {r[0] for r in conn.execute('SELECT user_id FROM attempts WHERE exam_id = ?', (exam_id,))}
            if questions != old:
                if taken_by:
                    raise HTTPException(409, 'Questions can no longer change, as a candidate has opened this exam')
                conn.execute('DELETE FROM questions WHERE exam_id = ?', (exam_id,))
                conn.executemany('INSERT INTO questions (exam_id, position, kind, prompt, options, correct, '
                                 'points) VALUES (?, ?, ?, ?, ?, ?, ?)',
                                 [(exam_id, i, *q) for i, q in enumerate(questions)])
            valid = {r[0] for r in conn.execute("SELECT id FROM users WHERE role = 'candidate'")}
            conn.execute('DELETE FROM enrolments WHERE exam_id = ?', (exam_id,))
            conn.executemany('INSERT INTO enrolments VALUES (?, ?)',
                             [(exam_id, u) for u in (set(body.candidates) & valid) | taken_by])
        return {'id': exam_id}

    @app.post('/api/exams')
    def add_exam(body: Exam, _=Depends(admin)):
        return save_exam(None, body)

    @app.put('/api/exams/{exam_id}')
    def edit_exam(exam_id: int, body: Exam, _=Depends(admin)):
        return save_exam(exam_id, body)

    @app.delete('/api/exams/{exam_id}')
    def delete_exam(exam_id: int, _=Depends(admin)):
        if db.one('SELECT id FROM attempts WHERE exam_id = ?', exam_id):
            raise HTTPException(409, 'Delete its attempts first')
        db.run('DELETE FROM exams WHERE id = ?', exam_id)
        return {}

    # --- Taking an exam ---

    @app.get('/api/my/exams')
    def my_exams(user=Depends(candidate)):
        return db.all('SELECT e.id, e.title, e.instructions, e.duration_min, e.opens_at, e.closes_at, '
                      'a.id attempt_id, a.status, a.ended_at FROM enrolments n JOIN exams e ON e.id = n.exam_id '
                      'LEFT JOIN attempts a ON a.exam_id = e.id AND a.user_id = n.user_id '
                      'WHERE n.user_id = ? AND e.published ORDER BY e.opens_at, e.id', user['id'])

    def check_open(exam_id):
        row, now = db.one('SELECT * FROM exams WHERE id = ?', exam_id), time.time()
        if not row or not row['published']:
            raise HTTPException(404, 'No such exam')
        if row['opens_at'] and now < row['opens_at']:
            raise HTTPException(409, 'This exam has not opened yet')
        if row['closes_at'] and now >= row['closes_at']:
            raise HTTPException(409, 'This exam has closed')
        return row

    @app.post('/api/my/exams/{exam_id}/attempt')
    def open_attempt(exam_id: int, body: Consent, user=Depends(candidate)):
        if not db.one('SELECT 1 FROM enrolments WHERE exam_id = ? AND user_id = ?', exam_id, user['id']):
            raise HTTPException(404, 'No such exam')
        check_open(exam_id)
        if not body.consent:
            raise HTTPException(422, 'You need to agree to being monitored to take this exam')
        db.run('INSERT OR IGNORE INTO attempts (exam_id, user_id, consent_at) VALUES (?, ?, ?)',
               exam_id, user['id'], time.time())
        return db.one('SELECT id FROM attempts WHERE exam_id = ? AND user_id = ?', exam_id, user['id'])

    @app.post('/api/attempts/{attempt_id}/frame')
    async def frame(request: Request, level: Optional[float] = None, attempt=Depends(own_attempt)):
        """A webcam frame as a JPEG, with how loud it has been since the previous one (0 to 1)"""
        if attempt['status'] not in ('ready', 'active'):
            raise HTTPException(409, 'This exam is over')
        data = b''
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_FRAME_BYTES:
                raise HTTPException(413, 'Frame too large')
        img = await run_in_threadpool(decode_jpeg, data)
        if img is None:
            raise HTTPException(422, 'Not a usable JPEG')

        def submit():
            session = hub.open(attempt['id'])
            if attempt['status'] == 'active' and not session.recording:    # after a server restart
                session.start()
            hub.submit(session, data, img, level if level is not None and 0 <= level <= 1 else None)
            # the attempt may have ended meanwhile
            if attempt_row(attempt['id'])['status'] not in ('ready', 'active'):
                hub.close(attempt['id'])
            return {'calibrated': session.calibrated, 'face': session.face_visible}
        return await run_in_threadpool(submit)

    @app.post('/api/attempts/{attempt_id}/start')
    def start(attempt=Depends(own_attempt)):
        row = check_open(attempt['exam_id'])
        session = hub.get(attempt['id'])
        if not session or not session.calibrated or time.time() - session.last_seen > GAP_SECONDS:
            raise HTTPException(409, 'The camera check has to finish first')
        now = time.time()
        deadline = min(now + row['duration_min'] * 60, row['closes_at'] or float('inf'))
        _, changed = db.run("UPDATE attempts SET status = 'active', started_at = ?, deadline = ? "
                            "WHERE id = ? AND status = 'ready'", now, deadline, attempt['id'])
        if not changed:
            raise HTTPException(409, 'This exam has already been started')
        session.start()
        return {}

    @app.get('/api/attempts/{attempt_id}/paper')
    def paper(attempt=Depends(active_attempt)):
        saved = db.all('SELECT question_id, value FROM answers WHERE attempt_id = ?', attempt['id'])
        answers = {a['question_id']: a['value'] for a in saved}
        return {'title': attempt['title'], 'questions': [
            {**{k: q[k] for k in ('id', 'kind', 'prompt', 'options', 'points')}, 'answer': answers.get(q['id'], '')}
            for q in questions_of(attempt['exam_id'])]}

    @app.put('/api/attempts/{attempt_id}/answers/{question_id}')
    def answer(question_id: int, body: Answer, attempt=Depends(active_attempt)):
        if not db.one('SELECT id FROM questions WHERE id = ? AND exam_id = ?', question_id, attempt['exam_id']):
            raise HTTPException(404, 'No such question')
        # checks the status again in the same statement, in case the attempt just ended
        _, changed = db.run(
            "INSERT INTO answers (attempt_id, question_id, value, saved_at) "
            "SELECT id, ?, ?, ? FROM attempts WHERE id = ? AND status = 'active' "
            "ON CONFLICT DO UPDATE SET value = excluded.value, saved_at = excluded.saved_at",
            question_id, body.value, time.time(), attempt['id'])
        if not changed:
            raise HTTPException(409, 'This exam is not in progress')
        return {}

    @app.post('/api/attempts/{attempt_id}/submit')
    def submit_attempt(attempt=Depends(active_attempt)):
        finish(attempt['id'], 'submitted', 'Submitted by the candidate')
        return {}

    @app.get('/api/attempts/{attempt_id}/state')
    def state(attempt=Depends(own_attempt)):
        """Polled by the exam page. Doesn't include violations, which only the proctor sees."""
        left = attempt['deadline'] - time.time() if attempt['deadline'] else None
        return {'status': attempt['status'], 'title': attempt['title'], 'seconds_left': left,
                'end_reason': attempt['end_reason'],
                'messages': db.all('SELECT id, body, created_at FROM messages WHERE attempt_id = ? ORDER BY id',
                                   attempt['id'])}

    # --- Watching and reviewing ---

    def events_of(attempt_id):
        rows = db.all('SELECT v.*, u.name decided_by_name FROM events v LEFT JOIN users u ON u.id = v.decided_by '
                      'WHERE attempt_id = ? ORDER BY start, v.id', attempt_id)
        return [{**r, 'severity': severity(r['kind'])} for r in rows]

    @app.get('/api/live')
    def live(_=Depends(staff)):
        """Candidates in or about to start an exam, those who most need attention first"""
        result = []
        for a in db.all("SELECT a.id, a.status, a.deadline, e.title, u.name FROM attempts a "
                        "JOIN exams e ON e.id = a.exam_id JOIN users u ON u.id = a.user_id "
                        "WHERE a.status IN ('ready', 'active')"):
            session = hub.get(a['id'])
            if a['status'] == 'ready' and not session:
                continue
            events = events_of(a['id'])
            current = [{'kind': e['kind'], 'severity': e['severity']} for e in events if e['end'] is None]
            result.append({
                **a, 'seconds_left': a['deadline'] - time.time() if a['deadline'] else None,
                'online': bool(session) and time.time() - session.last_seen < GAP_SECONDS,
                'current': current, 'score': attention_score(events), 'flags': len(events),
                'recent': [{k: e[k] for k in ('id', 'kind', 'severity', 'start')} for e in events[-4:]][::-1]})
        return sorted(result, key=lambda a: (-max([SEVERITY.get(c['kind'], 1) for c in a['current']], default=0),
                                             -a['score'], a['name']))

    @app.get('/api/attempts/{attempt_id}/live.jpg')
    def live_image(attempt_id: int, _=Depends(staff)):
        session = hub.get(attempt_id)
        if not session or not session.latest:
            raise HTTPException(404, 'No image')
        return Response(session.latest, media_type='image/jpeg')

    @app.post('/api/attempts/{attempt_id}/messages')
    def send_message(attempt_id: int, body: Message, user=Depends(staff)):
        if attempt_row(attempt_id)['status'] != 'active':
            raise HTTPException(409, 'This exam is not in progress')
        db.run('INSERT INTO messages (attempt_id, sender_id, body, created_at) VALUES (?, ?, ?, ?)',
               attempt_id, user['id'], body.body, time.time())
        return {}

    @app.post('/api/attempts/{attempt_id}/terminate')
    def terminate(attempt_id: int, body: Reason, user=Depends(staff)):
        if not finish(attempt_id, 'terminated', f"Ended by {user['name']}: {body.reason}"):
            raise HTTPException(409, 'This exam is not in progress')
        return {}

    def results(exam_id):
        total = db.one('SELECT COALESCE(SUM(points), 0) p FROM questions WHERE exam_id = ?', exam_id)['p']
        rows = db.all(
            "SELECT a.id, a.status, a.started_at, a.ended_at, a.end_reason, a.outcome, a.review_note, "
            "u.name, u.email, (SELECT COALESCE(SUM(points), 0) FROM answers WHERE attempt_id = a.id) marks, "
            "(SELECT COUNT(*) FROM answers n JOIN questions q ON q.id = n.question_id WHERE "
            "n.attempt_id = a.id AND q.kind = 'text' AND n.points IS NULL AND n.value != '') unmarked "
            "FROM attempts a JOIN users u ON u.id = a.user_id WHERE a.exam_id = ?", exam_id)
        for r in rows:
            events = events_of(r['id'])
            r.update(total=total, flags=len(events), score=attention_score(events),
                     unreviewed=sum(e['decision'] is None for e in events))
        return sorted(rows, key=lambda r: (-r['score'], r['name']))

    @app.get('/api/exams/{exam_id}/results')
    def exam_results(exam_id: int, _=Depends(staff)):
        return results(exam_id)

    @app.get('/api/exams/{exam_id}/results.csv')
    def results_csv(exam_id: int, _=Depends(staff)):
        columns = ['name', 'email', 'status', 'marks', 'total', 'unmarked', 'flags', 'score', 'outcome',
                   'review_note']

        def cell(value):    # stop spreadsheets from running a name or note as a formula
            return "'" + value if isinstance(value, str) and value[:1] in ('=', '+', '-', '@', '\t', '\r') else value
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(columns)
        writer.writerows([cell(r[c]) for c in columns] for r in results(exam_id))
        return Response('\ufeff' + out.getvalue(), media_type='text/csv', headers={
            'Content-Disposition': f'attachment; filename="exam{exam_id}-results.csv"'})

    @app.get('/api/attempts/{attempt_id}')
    def attempt(attempt_id: int, _=Depends(staff)):
        row, events = attempt_row(attempt_id), events_of(attempt_id)
        saved = {a['question_id']: a for a in db.all('SELECT * FROM answers WHERE attempt_id = ?', attempt_id)}
        reviewer = db.one('SELECT name FROM users WHERE id = ?', row['reviewed_by'])
        return {**row, 'events': events, 'score': attention_score(events), 'summary': summarise(row, events),
                'reviewer': reviewer and reviewer['name'],
                'messages': db.all('SELECT m.body, m.created_at, u.name sender FROM messages m JOIN users u '
                                   'ON u.id = m.sender_id WHERE attempt_id = ? ORDER BY m.id', attempt_id),
                'answers': [{**q, 'value': saved.get(q['id'], {}).get('value', ''),
                             'awarded': saved.get(q['id'], {}).get('points')}
                            for q in questions_of(row['exam_id'])]}

    @app.put('/api/events/{event_id}/decision')
    def decide(event_id: int, body: Decision, user=Depends(staff)):
        _, changed = db.run('UPDATE events SET decision = ?, note = ?, decided_by = ?, decided_at = ? WHERE id = ?',
                            body.decision, body.note, user['id'], time.time(), event_id)
        if not changed:
            raise HTTPException(404, 'No such event')
        return {}

    @app.get('/api/events/{event_id}/{media}')
    def event_media(event_id: int, media: Literal['snapshot', 'clip'], _=Depends(staff)):
        row = db.one('SELECT attempt_id, snapshot, clip FROM events WHERE id = ?', event_id)
        path = row and row[media] and evidence.path(row['attempt_id'], row[media])
        if not path or not path.exists():
            raise HTTPException(404, 'Not available')
        return FileResponse(path, media_type='image/jpeg' if media == 'snapshot' else 'video/webm')

    @app.put('/api/attempts/{attempt_id}/answers/{question_id}/mark')
    def mark(attempt_id: int, question_id: int, body: Mark, _=Depends(staff)):
        row = attempt_row(attempt_id)
        question = db.one("SELECT points FROM questions WHERE id = ? AND exam_id = ? AND kind = 'text'",
                          question_id, row['exam_id'])
        if not question:
            raise HTTPException(404, 'No such written question')
        if row['status'] in ('ready', 'active'):
            raise HTTPException(409, 'The exam is still in progress')
        if body.points > question['points']:
            raise HTTPException(422, f"At most {question['points']:g} points")
        _, changed = db.run('UPDATE answers SET points = ? WHERE attempt_id = ? AND question_id = ?',
                            body.points, attempt_id, question_id)
        if not changed:
            raise HTTPException(409, 'This question was not answered')
        return {}

    @app.put('/api/attempts/{attempt_id}/review')
    def review(attempt_id: int, body: Review, user=Depends(staff)):
        if attempt_row(attempt_id)['status'] in ('ready', 'active'):
            raise HTTPException(409, 'The exam is still in progress')
        db.run('UPDATE attempts SET outcome = ?, review_note = ?, reviewed_by = ?, reviewed_at = ? WHERE id = ?',
               body.outcome, body.note, user['id'], time.time(), attempt_id)
        return {}

    @app.delete('/api/attempts/{attempt_id}')
    def delete_attempt(attempt_id: int, _=Depends(admin)):
        """Deletes an attempt with all its evidence, after which the candidate can take the exam again"""
        if attempt_row(attempt_id)['status'] == 'active':
            raise HTTPException(409, 'End the exam first')
        hub.close(attempt_id)
        db.run('DELETE FROM attempts WHERE id = ?', attempt_id)
        # on the thread that writes clips, so that none are still being written
        evidence.pool.submit(shutil.rmtree, evidence.folder / str(attempt_id), True).result()
        return {}

    # --- Pages ---

    @app.get('/', include_in_schema=False)
    def index():
        return FileResponse(STATIC / 'index.html')

    app.mount('/static', StaticFiles(directory=STATIC), name='static')
    return app


def create_user(db, email, name, role, password):
    return db.run('INSERT INTO users (email, name, role, password, created_at) VALUES (?, ?, ?, ?, ?)',
                  email.strip().lower(), name.strip(), role, hash_password(password), time.time())[0]
