// The candidate's pages: their exams, the camera check and the exam itself.
import { act, api, dateTime, duration, el, show, toast } from './common.js';

const status = exam => {
  const now = Date.now() / 1000;
  if (exam.status === 'submitted') return ['Submitted', 'good'];
  if (exam.status === 'terminated') return ['Ended by the proctor', 'high'];
  if (exam.status === 'active') return ['In progress', 'medium'];
  if (exam.opens_at && now < exam.opens_at) return [`Opens ${dateTime(exam.opens_at)}`, ''];
  if (exam.closes_at && now >= exam.closes_at) return ['Closed', ''];
  return ['Open', 'good'];
};

async function examList() {
  const exams = await api('GET', '/my/exams');
  show(el('h1', {}, 'Your exams'),
    exams.length ? null : el('p', { className: 'muted' }, 'You have no exams yet. They appear here once you are enrolled.'),
    exams.map(exam => {
      const [text, kind] = status(exam);
      const canOpen = text === 'Open' || exam.status === 'active';
      return el('div', { className: 'card' },
        el('div', { className: 'row between' }, el('h3', {}, exam.title), el('span', { className: `tag ${kind}` }, text)),
        el('p', { className: 'muted small' }, `${exam.duration_min} minutes`,
          exam.closes_at ? `, closes ${dateTime(exam.closes_at)}` : ''),
        canOpen && el('a', { className: 'button', href: exam.status === 'active' ? `#/exam/${exam.attempt_id}` : `#/begin/${exam.id}` },
          exam.status === 'active' ? 'Return to exam' : 'Begin'));
    }));
}

async function begin(examId) {
  const exam = (await api('GET', '/my/exams')).find(e => e.id === Number(examId));
  if (!exam) throw new Error('This exam is not available.');
  const agree = el('input', { type: 'checkbox', required: true });
  show(el('h1', {}, exam.title),
    exam.instructions && el('p', { className: 'pre' }, exam.instructions),
    el('form', { className: 'card', onsubmit: act(async () => {
      const attempt = await api('POST', `/my/exams/${exam.id}/attempt`, { consent: agree.checked });
      location.hash = `#/exam/${attempt.id}`;
    }) },
    el('h3', {}, 'How you will be monitored'),
    el('ul', {},
      el('li', {}, 'Your webcam is checked for looking away, other people, phones and leaving your seat.'),
      el('li', {}, 'Your microphone is only used to measure loudness. Sound is not recorded or sent.'),
      el('li', {}, 'When something is flagged, a picture and a video clip of up to about 15 seconds are saved.'),
      el('li', {}, 'Flags are not proof of cheating. A person looks at them and decides.')),
    el('label', { className: 'check' }, agree, 'I understand and agree to being monitored during this exam'),
    el('button', {}, 'Continue to camera check')));
}

// Sends webcam frames and loudness to the server until stopped.
class Monitor {
  async open() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      // these would even out the loudness that is being measured
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    this.video = el('video', { muted: true, playsInline: true, srcObject: this.stream });
    await this.video.play();
    this.canvas = document.createElement('canvas');
    this.audio = new AudioContext();
    this.analyser = this.audio.createAnalyser();
    this.audio.createMediaStreamSource(this.stream).connect(this.analyser);
    this.samples = new Float32Array(this.analyser.fftSize);
    this.level = 0;
  }

  start(attemptId, onresult) {
    this.path = `/attempts/${attemptId}/frame`;
    this.onresult = onresult;
    this.worker = new Worker('/static/ticker.js');
    this.worker.onmessage = () => this.tick();
    this.listener = setInterval(() => this.listen(), 40);
  }

  listen() {
    this.analyser.getFloatTimeDomainData(this.samples);
    this.level = Math.max(this.level, Math.sqrt(this.samples.reduce((sum, x) => sum + x * x, 0) / this.samples.length));
  }

  async tick() {
    if (this.busy || !this.video.videoWidth) return;    // never queue up frames on a slow connection
    this.busy = true;
    try {
      // a camera that was unplugged or switched off must not look like a still image
      if (!this.stream.getVideoTracks().every(t => t.readyState === 'live' && !t.muted))
        throw new Error('The camera has stopped. Reconnect it and reload this page.');
      this.canvas.width = 640;
      this.canvas.height = Math.round(640 * this.video.videoHeight / this.video.videoWidth);
      this.canvas.getContext('2d').drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
      const jpeg = await new Promise(done => this.canvas.toBlob(done, 'image/jpeg', 0.8));
      if (this.audio.state === 'suspended') this.audio.resume();
      this.listen();
      const level = Math.min(this.level, 1);
      this.level = 0;
      const query = this.audio.state === 'running' ? `?level=${level}` : '';
      this.onresult(await api('POST', this.path + query, jpeg), null);
    } catch (error) {
      this.onresult(null, error);
    }
    this.busy = false;
  }

  close() {
    this.worker?.terminate();
    clearInterval(this.listener);
    if (this.audio && this.audio.state !== 'closed') this.audio.close();
    this.stream?.getTracks().forEach(t => t.stop());
  }
}

async function exam(attemptId) {
  const path = `/attempts/${attemptId}`;
  const monitor = new Monitor();
  let stopped = false, poll = null, countdown = null;
  const stop = () => {
    stopped = true;
    clearInterval(poll);
    clearInterval(countdown);
    monitor.close();
  };

  function finished(state) {
    stop();
    show(el('h1', {}, state.status === 'submitted' ? 'Your exam is submitted' : 'Your exam was ended'),
      el('p', {}, state.end_reason || ''), el('a', { className: 'button', href: '#/' }, 'Back to your exams'));
  }

  let state = await api('GET', `${path}/state`);
  if (['submitted', 'terminated'].includes(state.status)) return finished(state);

  show(el('h1', {}, state.title), el('p', {}, 'Allow the use of your camera and microphone when the browser asks.'));
  try {
    await monitor.open();
  } catch (error) {
    monitor.close();
    show(el('h1', {}, 'Camera and microphone needed'),
      el('p', {}, 'Both are needed for this exam. Check that they are connected, not used by another app, ' +
        'and allowed for this site in the browser\'s address bar.'),
      el('p', { className: 'muted small' }, `${error.name}: ${error.message}`),
      el('button', { onclick: () => location.reload() }, 'Try again'));
    return;
  }

  async function takeExam() {
    const paper = await api('GET', `${path}/paper`);
    const timer = el('span', { className: 'timer', role: 'timer' });
    const saved = el('span', { className: 'muted small' }, 'Answers are saved as you go');
    const notices = el('div', { 'aria-live': 'assertive' });
    const unsaved = new Map();      // question id -> value
    let endsAt = 0, shown = 0, saving = null, typing = null;

    // One save at a time, so that an older answer can't overwrite a newer one.
    async function save() {
      if (saving) { await saving; if (unsaved.size) return save(); return; }
      saving = (async () => {
        for (const [id, value] of [...unsaved]) {
          await api('PUT', `${path}/answers/${id}`, { value });
          if (unsaved.get(id) === value) unsaved.delete(id);
        }
      })();
      try {
        await saving;
        saved.textContent = unsaved.size ? 'Saving...' : 'All answers saved';
      } catch (error) {
        saved.textContent = `Not saved yet, retrying: ${error.message}`;
        throw error;
      } finally { saving = null; }
    }
    function changed(question, value, delay) {
      unsaved.set(question.id, value);
      saved.textContent = 'Saving...';
      clearTimeout(typing);
      typing = setTimeout(() => save().catch(() => {}), delay);
    }

    async function refresh() {
      try {
        const state = await api('GET', `${path}/state`);
        if (stopped) return;
        if (state.status !== 'active') return finished(state);
        endsAt = Date.now() + state.seconds_left * 1000;
        for (const message of state.messages.filter(m => m.id > shown)) {
          shown = message.id;
          const box = el('div', { className: 'notice row between' },
            el('span', {}, el('strong', {}, 'Message from the proctor: '), message.body),
            el('button', { className: 'quiet small', onclick: () => box.remove() }, 'Dismiss'));
          notices.append(box);
        }
        if (unsaved.size && !saving) save().catch(() => {});
      } catch (error) { saved.textContent = `Connection problem: ${error.message}`; }
    }

    monitor.video.className = 'mirror';
    show(el('div', { className: 'exambar row between' }, timer, saved, monitor.video), notices,
      el('h1', {}, paper.title),
      paper.questions.map((q, i) => el('fieldset', { className: 'card' },
        el('legend', { className: 'muted small' }, `Question ${i + 1} (${q.points} point${q.points === 1 ? '' : 's'})`),
        el('p', { className: 'pre' }, q.prompt),
        q.kind === 'text'
          ? el('textarea', { value: q.answer, maxLength: 20000, 'aria-label': `Answer to question ${i + 1}`, oninput: e => changed(q, e.target.value, 800) })
          : q.options.map((option, n) => el('label', { className: 'check option' },
            el('input', { type: 'radio', name: `q${q.id}`, checked: q.answer === String(n), onchange: () => changed(q, String(n), 0) }), option)))),
      el('button', { onclick: act(async () => {
        await save();
        if (!confirm('Submit your exam? You can\'t change your answers afterwards.')) return;
        await api('POST', `${path}/submit`);
        await refresh();
      }) }, 'Submit exam'));
    monitor.video.play();
    await refresh();
    if (stopped) return;
    poll = setInterval(refresh, 2000);
    countdown = setInterval(() => {
      const left = (endsAt - Date.now()) / 1000;
      timer.textContent = duration(left);
      timer.classList.toggle('short', left < 300);
      // save what was just typed before time runs out
      if (left < 2 && unsaved.size && !saving) save().catch(() => {});
    }, 250);
  }

  if (state.status === 'active') {
    let warned = 0;
    monitor.start(attemptId, (_, error) => {
      if (error && error.status !== 409 && Date.now() - warned > 10000) { warned = Date.now(); toast(error.message); }
    });
    await takeExam();
    return stop;
  }

  // camera check
  const info = el('p', { role: 'status' }, 'Starting the camera check...');
  const go = el('button', { disabled: true, onclick: act(async () => {
    await api('POST', `${path}/start`);
    await takeExam();
  }) }, 'Start exam');
  monitor.video.className = 'checkcam mirror';
  show(el('h1', {}, state.title),
    el('div', { className: 'card' }, el('h3', {}, 'Camera check'),
      el('ol', { className: 'steps' },
        el('li', {}, 'Sit as you will during the exam, with your face, hands and desk in view.'),
        el('li', {}, 'Look at the screen with your mouth closed, keep still and stay quiet for a few seconds.')),
      monitor.video, info, go,
      el('p', { className: 'muted small' }, 'The time starts when you press Start exam.')));
  monitor.video.play();
  let warned = 0;
  monitor.start(attemptId, (result, error) => {
    if (error) {
      info.textContent = error.message;
      if (error.status !== 409 && Date.now() - warned > 10000) { warned = Date.now(); toast(error.message); }
      return;
    }
    go.disabled = !result.calibrated;
    info.textContent = result.calibrated ? 'Ready. You can start when you like.'
      : result.face ? 'Measuring. Hold still and look at the screen.' : 'Your face can\'t be seen. Check the lighting and the camera.';
  });
  return stop;
}

export const candidatePages = { home: 'exams', nav: [['exams', 'Your exams']], pages: { exams: examList, begin, exam } };
