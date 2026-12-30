// Helpers shared by all pages.

export async function api(method, path, body) {
  const options = { method };
  if (body instanceof Blob) options.body = body;
  else if (body !== undefined) {
    options.body = JSON.stringify(body);
    options.headers = { 'Content-Type': 'application/json' };
  }
  const response = await fetch('/api' + path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    // validation errors come as a list of {loc, msg}
    const detail = Array.isArray(data.detail)
      ? data.detail.map(d => `${d.loc.slice(1).join(' ')}: ${d.msg}`).join('; ') : data.detail;
    const error = new Error(detail || `The server answered with an error (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return data;
}

// Creates an element. Text is always inserted as text, never as HTML, so names and
// answers can't inject anything into the page.
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key in node && key !== 'list') node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.flat().filter(c => c !== null && c !== undefined && c !== false));
  return node;
}

export const main = document.getElementById('main');

export function show(...children) {
  main.replaceChildren(...children.flat().filter(Boolean));
}

let toastTimer;
export function toast(text) {
  const box = document.getElementById('toast');
  box.textContent = text;
  box.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => box.classList.remove('show'), 4000);
}

// Wraps an event handler so that errors are shown and the button can't be pressed twice.
export const act = handler => async event => {
  event.preventDefault();
  const button = event.submitter || (event.currentTarget.tagName === 'BUTTON' ? event.currentTarget : null);
  if (button) button.disabled = true;
  try { await handler(event); } catch (error) { toast(error.message); }
  if (button) button.disabled = false;
};

export const duration = seconds => {
  const s = Math.max(0, Math.floor(seconds)), pad = n => String(n).padStart(2, '0');
  return s >= 3600 ? `${Math.floor(s / 3600)}:${pad(Math.floor(s / 60) % 60)}:${pad(s % 60)}`
    : `${pad(Math.floor(s / 60))}:${pad(s % 60)}`;
};
export const dateTime = t => t ? new Date(t * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '';
export const clock = t => new Date(t * 1000).toLocaleTimeString();
