// Pages for proctors and admins: live view, exams, results, reports and people.
import { act, api, clock, dateTime, duration, el, show, toast } from './common.js';

const tag = (text, kind = '') => el('span', { className: `tag ${kind}` }, text);
const ago = (event, start) => duration(event.start - start);
let admin = false;

async function message(id) {
  const body = prompt('Message to the candidate:');
  if (!body?.trim()) return;
  await api('POST', `/attempts/${id}/messages`, { body: body.trim() });
  toast('Message sent');
}
async function terminate(id) {
  const reason = prompt('End this candidate\'s exam now? This can\'t be undone. The candidate will see your reason:');
  if (!reason?.trim()) return;
  await api('POST', `/attempts/${id}/terminate`, { reason: reason.trim() });
  toast('Exam ended');
}

// --- Live view ---

async function live() {
  const wall = el('div', { className: 'wall' });
  const empty = el('p', { className: 'muted' }, 'Nobody is taking an exam right now. Candidates appear here from their camera check onwards.');
  show(el('h1', {}, 'Live'), empty, wall);
  const seats = new Map();    // attempt id -> elements, kept between updates so that buttons stay usable

  function seat(a) {
    const s = { image: el('img', { alt: `Webcam of ${a.name}`, hidden: true }), now: el('div', { className: 'now' }),
      state: el('span', { className: 'muted small' }), score: el('span', { className: 'small' }), list: el('ul'), loading: false };
    s.image.onload = () => { s.image.hidden = false; s.loading = false; };
    s.image.onerror = () => { s.image.hidden = true; s.loading = false; };
    s.controls = el('div', { className: 'row' },
      el('button', { className: 'small', onclick: act(() => message(a.id)) }, 'Message'),
      el('a', { className: 'button quiet small', href: `#/report/${a.id}` }, 'Report'),
      el('button', { className: 'danger small', onclick: act(() => terminate(a.id)) }, 'End exam'));
    s.root = el('article', {}, el('div', { className: 'view' }, el('span', {}, 'No picture'), s.image, s.now),
      el('div', { className: 'body' }, el('div', { className: 'row between' }, el('h3', {}, a.name), s.state),
        el('div', { className: 'muted small' }, a.title), s.score, s.list, s.controls));
    return s;
  }

  let stopped = false, timer;
  async function refresh() {
    try {
      const attempts = await api('GET', '/live');
      if (stopped) return;
      empty.hidden = attempts.length > 0;
      for (const id of [...seats.keys()].filter(id => !attempts.some(a => a.id === id))) {
        seats.get(id).root.remove();
        seats.delete(id);
      }
      attempts.forEach((a, i) => {
        if (!seats.has(a.id)) seats.set(a.id, seat(a));
        const s = seats.get(a.id);
        const worst = ['high', 'medium', 'low'].find(l => a.current.some(c => c.severity === l)) || '';
        s.root.className = `seat ${worst}`;
        s.now.replaceChildren(...a.current.map(c => tag(c.kind, c.severity)));
        s.state.textContent = a.status === 'ready' ? 'Camera check' : `${duration(a.seconds_left)} left`;
        s.score.textContent = `${a.flags} flag${a.flags === 1 ? '' : 's'}, attention score ${a.score}`;
        s.list.replaceChildren(...a.recent.map(e => el('li', {}, `${clock(e.start)}  `, tag(e.kind, e.severity))));
        s.controls.hidden = a.status === 'ready';
        if (a.online && !s.loading) { s.loading = true; s.image.src = `/api/attempts/${a.id}/live.jpg?t=${Date.now()}`; }
        if (!a.online) s.image.hidden = true;
        // most urgent first; only moved when the order changed
        if (wall.children[i] !== s.root) wall.insertBefore(s.root, wall.children[i] || null);
      });
    } catch (error) { if (!stopped) toast(error.message); }
    if (!stopped) timer = setTimeout(refresh, 1000);
  }
  await refresh();
  return () => { stopped = true; clearTimeout(timer); };
}

// --- Exams ---

async function exams() {
  const rows = await api('GET', '/exams');
  show(el('div', { className: 'row between' }, el('h1', {}, 'Exams'), admin && el('a', { className: 'button', href: '#/edit' }, 'New exam')),
    rows.length ? el('div', { className: 'scroll' }, el('table', {},
      el('thead', {}, el('tr', {}, ['Exam', 'State', 'Opens', 'Closes'].map(t => el('th', {}, t)),
        ['Questions', 'Candidates', 'Attempts'].map(t => el('th', { className: 'num' }, t)), el('th'))),
      el('tbody', {}, rows.map(e => el('tr', {},
        el('td', {}, el('strong', {}, e.title), el('div', { className: 'muted small' }, `${e.duration_min} minutes`)),
        el('td', {}, e.published ? tag('Published', 'good') : tag('Draft')),
        el('td', {}, dateTime(e.opens_at) || 'Any time'), el('td', {}, dateTime(e.closes_at) || 'Never'),
        [e.questions, e.candidates, e.attempts].map(n => el('td', { className: 'num' }, n)),
        el('td', {}, el('div', { className: 'row' }, el('a', { href: `#/results/${e.id}` }, 'Results'),
          admin && el('a', { href: `#/edit/${e.id}` }, 'Edit'))))))))
      : el('p', { className: 'muted' }, 'There are no exams yet.'));
}

const toInput = t => t ? new Date(t * 1000 - new Date(t * 1000).getTimezoneOffset() * 60000).toISOString().slice(0, 16) : '';
const fromInput = text => text ? new Date(text).getTime() / 1000 : null;

async function edit(id) {
  const exam = id ? await api('GET', `/exams/${id}`)
    : { title: '', instructions: '', duration_min: 60, published: 0, questions: [], candidates: [], attempts: 0 };
  const candidates = (await api('GET', '/users')).filter(u => u.role === 'candidate');
  const locked = exam.attempts > 0;

  const title = el('input', { required: true, maxLength: 200, value: exam.title });
  const instructions = el('textarea', { value: exam.instructions, maxLength: 5000 });
  const minutes = el('input', { type: 'number', min: 1, max: 600, required: true, value: exam.duration_min });
  const opens = el('input', { type: 'datetime-local', value: toInput(exam.opens_at) });
  const closes = el('input', { type: 'datetime-local', value: toInput(exam.closes_at) });
  const published = el('input', { type: 'checkbox', checked: Boolean(exam.published) });
  const list = el('div');
  const readers = [];     // functions that read each question back from the form
  let count = 0;

  function addQuestion(q) {
    const name = `correct${count++}`;
    const prompt = el('textarea', { required: true, value: q.prompt, disabled: locked });
    const points = el('input', { type: 'number', min: 0.5, step: 0.5, required: true, value: q.points, disabled: locked });
    const options = el('div');
    const addOption = (text, correct) => {
      const row = el('div', { className: 'row' },
        el('input', { type: 'radio', name, checked: correct, disabled: locked, style: 'width:auto', 'aria-label': 'Correct option' }),
        el('input', { value: text, required: true, disabled: locked, style: 'flex:1;width:auto', 'aria-label': 'Option' }),
        !locked && el('button', { type: 'button', className: 'quiet small', onclick: () => row.remove() }, 'Remove'));
      options.append(row);
    };
    q.options.forEach((o, i) => addOption(o, i === q.correct));
    const read = () => {
      const rows = [...options.children];
      const correct = rows.findIndex(r => r.children[0].checked);
      return { kind: q.kind, prompt: prompt.value, points: Number(points.value),
        options: rows.map(r => r.children[1].value), correct: q.kind === 'choice' && correct >= 0 ? correct : null };
    };
    readers.push(read);
    const card = el('div', { className: 'card' },
      el('div', { className: 'row between' }, el('h3', {}, q.kind === 'choice' ? 'Multiple choice' : 'Written answer'),
        !locked && el('button', { type: 'button', className: 'quiet small', onclick: () => {
          readers.splice(readers.indexOf(read), 1);
          card.remove();
        } }, 'Remove question')),
      el('label', {}, 'Question', prompt),
      q.kind === 'choice' && el('div', {}, el('p', { className: 'muted small' }, 'Select the correct option.'), options,
        !locked && el('p', {}, el('button', { type: 'button', className: 'quiet small', onclick: () => addOption('', false) }, 'Add option'))),
      el('label', {}, 'Points', points));
    list.append(card);
  }
  exam.questions.forEach(addQuestion);

  const boxes = candidates.map(c => [c.id, el('input', { type: 'checkbox', checked: exam.candidates.includes(c.id) }), c]);
  show(el('h1', {}, id ? 'Edit exam' : 'New exam'),
    el('form', { onsubmit: act(async () => {
      await api(id ? 'PUT' : 'POST', id ? `/exams/${id}` : '/exams', {
        title: title.value, instructions: instructions.value, duration_min: Number(minutes.value),
        opens_at: fromInput(opens.value), closes_at: fromInput(closes.value), published: published.checked,
        questions: readers.map(read => read()), candidates: boxes.filter(b => b[1].checked).map(b => b[0]) });
      toast('Exam saved');
      location.hash = '#/exams';
    }) },
    el('div', { className: 'card' }, el('label', {}, 'Title', title), el('label', {}, 'Instructions', instructions),
      el('div', { className: 'grid' }, el('label', {}, 'Minutes allowed', minutes), el('label', {}, 'Opens (optional)', opens), el('label', {}, 'Closes (optional)', closes)),
      el('label', { className: 'check' }, published, 'Published, so enrolled candidates can see and take it')),
    el('h2', {}, 'Questions'),
    locked && el('p', { className: 'muted' }, 'A candidate has already opened this exam, so its questions can no longer change.'),
    list,
    !locked && el('div', { className: 'row' },
      el('button', { type: 'button', className: 'quiet', onclick: () => addQuestion({ kind: 'choice', prompt: '', points: 1, options: ['', '', '', ''], correct: 0 }) }, 'Add multiple choice'),
      el('button', { type: 'button', className: 'quiet', onclick: () => addQuestion({ kind: 'text', prompt: '', points: 5, options: [] }) }, 'Add written answer')),
    el('h2', {}, 'Candidates'),
    el('div', { className: 'card' }, boxes.length ? boxes.map(([, box, c]) => el('label', { className: 'check' }, box, `${c.name} (${c.email})`))
      : el('p', {}, 'There are no candidates yet. ', el('a', { href: '#/people' }, 'Add some first'))),
    el('div', { className: 'row' }, el('button', {}, 'Save exam'), el('a', { className: 'button quiet', href: '#/exams' }, 'Cancel'),
      id && !locked && el('button', { type: 'button', className: 'danger', onclick: act(async () => {
        if (!confirm('Delete this exam?')) return;
        await api('DELETE', `/exams/${id}`);
        location.hash = '#/exams';
      }) }, 'Delete exam'))));
}

async function results(id) {
  const [exam, rows] = await Promise.all([api('GET', `/exams/${id}`), api('GET', `/exams/${id}/results`)]);
  const states = { ready: 'Not started', active: 'In progress', submitted: 'Submitted', terminated: 'Ended by proctor' };
  show(el('div', { className: 'row between' }, el('h1', {}, exam.title), el('a', { className: 'button quiet', href: `/api/exams/${id}/results.csv` }, 'Download CSV')),
    el('p', { className: 'muted' }, 'Sorted by attention score, which ranks who to review first. It is not a measure of guilt.'),
    rows.length ? el('div', { className: 'scroll' }, el('table', {},
      el('thead', {}, el('tr', {}, el('th', {}, 'Candidate'), el('th', {}, 'State'), ['Marks', 'Flags', 'Attention'].map(t => el('th', { className: 'num' }, t)), el('th', {}, 'Review'), el('th'))),
      el('tbody', {}, rows.map(r => el('tr', {},
        el('td', {}, r.name, el('div', { className: 'muted small' }, r.email)), el('td', {}, states[r.status]),
        el('td', { className: 'num' }, `${r.marks} / ${r.total}`, r.unmarked ? el('div', { className: 'muted small' }, `${r.unmarked} to mark`) : null),
        el('td', { className: 'num' }, r.flags, r.unreviewed ? el('div', { className: 'muted small' }, `${r.unreviewed} to review`) : null),
        el('td', { className: 'num' }, r.score),
        el('td', {}, r.outcome ? tag(r.outcome === 'clear' ? 'No concerns' : 'Concerns', r.outcome === 'clear' ? 'good' : 'high') : tag('Not signed off')),
        el('td', {}, el('a', { href: `#/report/${r.id}` }, 'Report')))))))
      : el('p', { className: 'muted' }, 'Nobody has opened this exam yet.'));
}

// --- Evidence report ---

async function report(id) {
  const a = await api('GET', `/attempts/${id}`);
  const over = !['ready', 'active'].includes(a.status);
  const start = a.started_at || a.consent_at, end = a.ended_at || Date.now() / 1000;
  const percent = t => 100 * Math.min(1, Math.max(0, (t - start) / Math.max(end - start, 1)));
  const reload = async () => { const y = scrollY; await report(id); scrollTo(0, y); };

  const eventCard = e => {
    const note = el('input', { value: e.note || '', maxLength: 2000, placeholder: 'Note (optional)', 'aria-label': 'Note' });
    const media = el('div', {}, e.snapshot ? el('img', { src: `/api/events/${e.id}/snapshot`, alt: `Webcam picture when "${e.kind}" was flagged`, loading: 'lazy' }) : el('span', { className: 'muted small' }, 'No picture'));
    const decide = decision => act(async () => {
      await api('PUT', `/events/${e.id}/decision`, { decision: e.decision === decision ? null : decision, note: note.value });
      await reload();
    });
    return el('div', { className: 'card event', id: `event${e.id}` }, media, el('div', {},
      el('div', { className: 'row between' }, el('h3', {}, e.kind), el('span', { className: 'row' },
        e.decision && tag(e.decision === 'confirmed' ? 'Confirmed' : 'Dismissed', e.decision === 'confirmed' ? 'high' : 'good'), tag(e.severity, e.severity))),
      el('p', { className: 'muted small' }, `${ago(e, start)} into the exam (${clock(e.start)}), `, e.end ? `lasted ${(e.end - e.start).toFixed(1)} s` : 'still going on',
        e.decided_by_name && e.decision ? `. Reviewed by ${e.decided_by_name}` : ''),
      note,
      el('p', { className: 'row', style: 'margin-top:10px' },
        el('button', { className: `quiet small ${e.decision === 'confirmed' ? 'on' : ''}`, onclick: decide('confirmed') }, 'Confirm'),
        el('button', { className: `quiet small ${e.decision === 'dismissed' ? 'on' : ''}`, onclick: decide('dismissed') }, 'Dismiss'),
        e.clip && el('button', { className: 'quiet small', onclick: event => {
          media.replaceChildren(el('video', { src: `/api/events/${e.id}/clip`, controls: true, autoplay: true, muted: true }));
          event.target.remove();
        } }, 'Play clip'),
        e.snapshot && !e.clip && el('span', { className: 'muted small' }, 'The clip is not ready yet'))));
  };

  const answerCard = (q, i) => {
    const mark = el('input', { type: 'number', min: 0, max: q.points, step: 0.5, required: true, value: q.awarded ?? '', style: 'width:110px', 'aria-label': 'Points' });
    return el('div', { className: 'card' },
      el('p', { className: 'pre' }, el('strong', {}, `${i + 1}. `), q.prompt),
      el('p', { className: 'pre' }, q.value === '' ? el('span', { className: 'muted' }, 'Not answered') : q.kind === 'choice' ? q.options[q.value] ?? q.value : q.value),
      q.kind === 'choice' && el('p', { className: 'muted small' }, `Correct answer: ${q.options[q.correct]}`),
      q.kind === 'text' && over && q.value !== ''
        ? el('form', { className: 'row', onsubmit: act(async () => {
          await api('PUT', `/attempts/${id}/answers/${q.id}/mark`, { points: Number(mark.value) });
          toast('Mark saved');
        }) }, mark, `of ${q.points} points`, el('button', { className: 'small' }, 'Save mark'))
        : el('p', { className: 'small' }, `${q.awarded ?? 0} of ${q.points} points`));
  };

  const outcome = el('select', {}, el('option', { value: 'clear' }, 'No concerns'), el('option', { value: 'concern' }, 'Concerns, to follow up'));
  outcome.value = a.outcome || 'clear';
  const note = el('textarea', { value: a.review_note || '', maxLength: 5000 });

  show(el('div', { className: 'row between' }, el('h1', {}, a.name), el('div', { className: 'row' },
    el('button', { className: 'quiet', onclick: () => print() }, 'Print or save as PDF'), el('a', { className: 'button quiet noprint', href: `#/results/${a.exam_id}` }, 'All results'))),
  el('p', { className: 'muted' }, `${a.title}. ${a.email}. `, a.started_at ? `Started ${dateTime(a.started_at)}. ` : '', a.end_reason || ''),
  el('div', { className: 'card' }, el('h3', {}, 'Summary'), el('p', {}, a.summary), el('p', { className: 'muted small' }, `Attention score ${a.score}. Flags are potential violations, not proof of cheating.`)),
  a.events.length > 0 && el('div', { className: 'timeline', role: 'img', 'aria-label': 'When each violation happened during the exam' },
    a.events.map(e => el('a', { className: e.severity, title: `${ago(e, start)} ${e.kind}`, style: `left:${percent(e.start)}%;width:${percent(e.end || end) - percent(e.start)}%`,
      onclick: () => document.getElementById(`event${e.id}`).scrollIntoView({ behavior: 'smooth', block: 'center' }) }))),
  el('h2', {}, `Flagged violations (${a.events.length})`),
  a.events.length ? a.events.map(eventCard) : el('p', { className: 'muted' }, 'Nothing was flagged.'),
  a.messages.length > 0 && el('div', {}, el('h2', {}, 'Messages sent'), a.messages.map(m => el('p', {}, el('span', { className: 'muted small' }, `${clock(m.created_at)}, ${m.sender}: `), m.body))),
  el('h2', {}, 'Answers'), a.answers.map(answerCard),
  over && el('div', {}, el('h2', {}, 'Sign-off'),
    el('form', { className: 'card', onsubmit: act(async () => {
      await api('PUT', `/attempts/${id}/review`, { outcome: outcome.value, note: note.value });
      toast('Signed off');
      await reload();
    }) }, a.reviewer && el('p', {}, `Signed off by ${a.reviewer} on ${dateTime(a.reviewed_at)}.`),
    el('label', {}, 'Outcome', outcome), el('label', {}, 'Note', note), el('button', {}, a.reviewer ? 'Update sign-off' : 'Sign off'))),
  admin && a.status !== 'active' && el('p', { className: 'noprint' }, el('button', { className: 'danger', onclick: act(async () => {
    if (!confirm('Delete this attempt with its answers and evidence? This can\'t be undone. The candidate can then take the exam again.')) return;
    await api('DELETE', `/attempts/${id}`);
    location.hash = `#/results/${a.exam_id}`;
  }) }, 'Delete attempt')));
}

// --- People ---

async function people() {
  const users = await api('GET', '/users');
  const name = el('input', { required: true, maxLength: 100 }), email = el('input', { type: 'email', required: true });
  const role = el('select', {}, ['candidate', 'proctor', 'admin'].map(r => el('option', {}, r)));
  const password = el('input', { required: true, minLength: 8, autocomplete: 'off' });
  show(el('h1', {}, 'People'),
    el('form', { className: 'card', onsubmit: act(async () => {
      await api('POST', '/users', { name: name.value, email: email.value, role: role.value, password: password.value });
      toast('Account added');
      await people();
    }) }, el('div', { className: 'grid' }, el('label', {}, 'Name', name), el('label', {}, 'Email', email), el('label', {}, 'Role', role),
      el('label', {}, 'Password (8 or more characters)', password)), el('button', {}, 'Add account')),
    el('div', { className: 'scroll' }, el('table', {}, el('thead', {}, el('tr', {}, ['Name', 'Email', 'Role', ''].map(t => el('th', {}, t)))),
      el('tbody', {}, users.map(u => el('tr', {}, el('td', {}, u.name), el('td', {}, u.email), el('td', {}, u.role),
        el('td', {}, el('button', { className: 'quiet small', onclick: act(async () => {
          const value = prompt(`New password for ${u.name} (8 or more characters). They will be signed out.`);
          if (!value) return;
          await api('PUT', `/users/${u.id}/password`, { password: value });
          toast('Password changed');
        }) }, 'Reset password'))))))));
}

export function staffPages(user) {
  admin = user.role === 'admin';
  const nav = [['live', 'Live'], ['exams', 'Exams']];
  const pages = { live, exams, results, report };
  if (admin) { nav.push(['people', 'People']); Object.assign(pages, { people, edit }); }
  return { nav, pages, home: 'live' };
}
