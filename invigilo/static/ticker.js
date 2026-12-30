// Timers in a background tab are slowed down by the browser, but not those in a worker.
setInterval(() => postMessage(0), 250);
