// "Run tests" on the public site: the exercise's real pytest tests, run in the browser by Pyodide.
// The learner's code is only ever written as solution.py next to the book's tests, so it can't replace them.
let worker = null, seq = 0, booted = false;
const pending = new Map();

function startWorker() {
  worker = new Worker("/static/pyodide-worker.js", { type: "module" });
  worker.onmessage = (e) => {
    const p = pending.get(e.data.id);
    if (!p) return;
    if (e.data.stage) { p.onStage?.(e.data.stage); return; }
    pending.delete(e.data.id);
    clearTimeout(p.timer);
    booted = true;
    if (e.data.error) p.reject(new Error(e.data.error)); else p.resolve(e.data.result);
  };
  worker.onerror = (e) => {
    for (const [, p] of pending) { clearTimeout(p.timer); p.reject(new Error(e.message || "Python failed to start.")); }
    pending.clear();
    worker = null;
  };
}

const exerciseFiles = new Map();
async function testFiles(book, exercise) {
  const k = `${book}/${exercise}`;
  if (!exerciseFiles.has(k)) {
    const r = await fetch(`/data/exercises/${encodeURIComponent(book)}/${encodeURIComponent(exercise)}.json`);
    if (!r.ok) throw new Error("Couldn't load this exercise's tests.");
    exerciseFiles.set(k, (await r.json()).files);
  }
  return exerciseFiles.get(k);
}

/**
 * Run the tests. onStage("loading" | "running") reports progress.
 * Resolves to { passed, total, all_passed, timed_out, output, tests } like the local server's runner.
 */
export async function runInBrowser(book, exercise, code, { onStage, timeoutMs } = {}) {
  const files = { ...(await testFiles(book, exercise)), "solution.py": code };
  if (!worker) startWorker();
  const id = ++seq;
  const limit = timeoutMs ?? (booted ? 30000 : 120000);   // the first run also downloads Python
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pending.delete(id);
      worker.terminate(); worker = null; booted = false;   // stop runaway code; the next run starts fresh
      resolve({ passed: 0, total: 0, all_passed: false, timed_out: true, tests: [],
                output: `Stopped after ${Math.round(limit / 1000)} s. Check for an infinite loop or a very slow solver call.` });
    }, limit);
    pending.set(id, { resolve, reject, onStage, timer });
    worker.postMessage({ id, files });
  });
}

/** "Run": execute the example snippet against the learner's solution.py. Resolves to { ok, output, timed_out }. */
export async function runSnippet(code, snippet, { onStage, timeoutMs } = {}) {
  if (!worker) startWorker();
  const id = ++seq;
  const limit = timeoutMs ?? (booted ? 20000 : 120000);
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pending.delete(id);
      worker.terminate(); worker = null; booted = false;
      resolve({ ok: false, timed_out: true, output: `Stopped after ${Math.round(limit / 1000)} s. Check for an infinite loop.` });
    }, limit);
    pending.set(id, { resolve, reject, onStage, timer });
    worker.postMessage({ id, files: { "solution.py": code }, snippet });
  });
}

export const pythonLoaded = () => booted;
