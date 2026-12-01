// Runs an exercise's pytest tests with Pyodide (Python compiled to WebAssembly), off the main thread.
// Message in:  { id, files: { "test_solution.py": "...", "solution.py": "...", ... } }
// Message out: { id, stage: "loading" | "running" } progress, then { id, result } or { id, error }.
// The page terminates this worker on a timeout (e.g. an infinite loop) and starts a fresh one.
// A module worker: importScripts() of the CDN build fails in some browsers, while an ES-module import works.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

let pyPromise = null;

const RUNNER = `
import io, json, os, sys, importlib
import xml.etree.ElementTree as ET
import pytest

for name, mod in list(sys.modules.items()):          # forget modules from earlier runs
    f = getattr(mod, "__file__", None) or ""
    if f.startswith("/run/"):
        del sys.modules[name]
importlib.invalidate_caches()
os.chdir(RUN_DIR)
buf = io.StringIO()
old_out, old_err = sys.stdout, sys.stderr
sys.stdout = sys.stderr = buf
try:
    code = pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", "--junitxml=report.xml", RUN_DIR])
finally:
    sys.stdout, sys.stderr = old_out, old_err
tests = []
if os.path.exists("report.xml"):
    for case in ET.parse("report.xml").getroot().iter("testcase"):
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        skipped = case.find("skipped") is not None
        msg = "" if problem is None else (problem.get("message") or "").strip()[:500]
        tests.append({"name": case.get("name", "?"), "passed": problem is None and not skipped,
                      "message": "skipped" if skipped else msg})
passed = sum(t["passed"] for t in tests)
json.dumps({"passed": passed, "total": len(tests), "all_passed": len(tests) > 0 and passed == len(tests),
            "timed_out": False, "output": buf.getvalue().replace(RUN_DIR, "<exercise>")[-20000:], "tests": tests})
`;

// "Run": execute example code next to the learner's solution.py, capturing output and tracebacks.
const SNIPPET = `
import io, json, os, sys, importlib, traceback
for name, mod in list(sys.modules.items()):
    f = getattr(mod, "__file__", None) or ""
    if f.startswith("/run/"):
        del sys.modules[name]
importlib.invalidate_caches()
os.chdir(RUN_DIR)
if RUN_DIR not in sys.path:
    sys.path.insert(0, RUN_DIR)
buf = io.StringIO()
old_out, old_err = sys.stdout, sys.stderr
sys.stdout = sys.stderr = buf
ok = True
try:
    code = compile(SNIPPET_CODE, "example.py", "exec")
    exec(code, {"__name__": "__main__"})
except BaseException:
    ok = False
    tb = traceback.format_exc()
    print(tb.replace(RUN_DIR + "/", ""), end="")
finally:
    sys.stdout, sys.stderr = old_out, old_err
    sys.path.remove(RUN_DIR)
json.dumps({"ok": ok, "output": buf.getvalue()[-20000:]})
`;

self.onmessage = async (event) => {
  const { id, files, snippet } = event.data;
  try {
    if (!pyPromise) {
      self.postMessage({ id, stage: "loading" });
      pyPromise = loadPyodide({ indexURL: PYODIDE });
    }
    const py = await pyPromise;
    const allCode = Object.values(files).join("\n") + "\n" + (snippet || "");
    await py.loadPackage(["pytest"]);
    await py.loadPackagesFromImports(allCode);
    if (/^\s*(import|from)\s+cvxpy\b/m.test(allCode)) await py.loadPackage(["cvxpy-base"]);
    self.postMessage({ id, stage: "running" });
    const dir = `/run/${id}`;
    py.FS.mkdirTree(dir);
    for (const [name, text] of Object.entries(files)) {
      const parts = name.split("/");
      if (parts.length > 1) py.FS.mkdirTree(`${dir}/${parts.slice(0, -1).join("/")}`);
      py.FS.writeFile(`${dir}/${name}`, text);
    }
    py.globals.set("RUN_DIR", dir);
    if (snippet != null) {
      await py.loadPackagesFromImports(snippet);
      py.globals.set("SNIPPET_CODE", snippet);
      self.postMessage({ id, result: JSON.parse(py.runPython(SNIPPET)) });
      return;
    }
    const result = JSON.parse(py.runPython(RUNNER));
    self.postMessage({ id, result });
  } catch (err) {
    self.postMessage({ id, error: String((err && err.message) || err) });
  }
};
