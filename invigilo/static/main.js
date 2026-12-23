// Signing in, and choosing the pages for each role.
import { act, api, el, main, show } from './common.js';
import { candidatePages } from './candidate.js';
import { staffPages } from './staff.js';

function loginPage() {
  document.getElementById('top').hidden = true;
  main.className = 'narrow';
  const email = el('input', { type: 'email', required: true, autocomplete: 'username' });
  const password = el('input', { type: 'password', required: true, autocomplete: 'current-password' });
  show(el('h1', {}, 'Invigilo'),
    el('form', { className: 'card', onsubmit: act(async () => {
      start(await api('POST', '/login', { email: email.value, password: password.value }));
    }) }, el('label', {}, 'Email', email), el('label', {}, 'Password', password), el('button', {}, 'Sign in')));
}

let stop = null;    // cleans up the current page, such as its timers

function start(user) {
  const { pages, nav, home } = user.role === 'candidate' ? candidatePages : staffPages(user);
  document.getElementById('top').hidden = false;
  document.getElementById('who').textContent = `${user.name} (${user.role})`;

  async function route() {
    if (stop) stop();
    stop = null;
    const [name, ...args] = location.hash.slice(2).split('/');
    const page = pages[name] ? name : home;
    document.getElementById('nav').replaceChildren(...nav.map(([key, title]) =>
      el('a', { href: `#/${key}`, className: key === page ? 'on' : '' }, title)));
    main.className = user.role === 'candidate' ? 'narrow' : '';
    try {
      stop = await pages[page](...args) || null;
    } catch (error) {
      if (error.status === 401) return location.reload();
      show(el('h1', {}, 'Something went wrong'), el('p', {}, error.message));
    }
  }
  window.onhashchange = route;
  route();
}

document.getElementById('logout').onclick = act(async () => {
  await api('POST', '/logout');
  location.href = '/';
});

api('GET', '/me').then(start, loginPage);
