// Python code editor (CodeMirror 6) for exercises, in the Atlas colours.
// CodeMirror's packages must share one copy of their core; esm.sh with pinned ?deps guarantees that.
// If the editor can't load (offline, CDN down), the plain textarea keeps working: nobody gets stuck.
const DEPS = "deps=@codemirror/state@6.7.6,@codemirror/view@6.44.2,@codemirror/language@6.13.1,@lezer/highlight@1.2.5";
const url = (pkg) => `https://esm.sh/${pkg}?${DEPS}`;

let modules = null;
function load() {
  modules ||= Promise.all([
    import(url("codemirror@6.0.2")),
    import(url("@codemirror/view@6.44.2")),
    import(url("@codemirror/commands@6.11.2")),
    import(url("@codemirror/language@6.13.1")),
    import(url("@codemirror/lang-python@6.2.1")),
    import(url("@lezer/highlight@1.2.5")),
  ]).then(([cm, view, commands, language, python, highlight]) => ({ cm, view, commands, language, python, highlight }));
  return modules;
}

function plain(textarea, { onRun, onChange }) {
  textarea.addEventListener("keydown", (e) => {
    if (e.key === "Tab" && !e.shiftKey) { e.preventDefault(); textarea.setRangeText("    ", textarea.selectionStart, textarea.selectionEnd, "end"); }
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && onRun) { e.preventDefault(); onRun(); }
  });
  if (onChange) textarea.addEventListener("input", onChange);
  return { get value() { return textarea.value; }, set value(v) { textarea.value = v; }, focus: () => textarea.focus(), rich: false };
}

/**
 * Turn a <textarea> into a Python editor. Returns { value (get/set), focus(), rich }.
 * opts: { onRun: () => void (Ctrl/Cmd+Enter), onChange, minLines }
 */
export async function pythonEditor(textarea, opts = {}) {
  let m;
  try { m = await load(); } catch { return plain(textarea, opts); }
  const { cm, view: V, commands, language, python, highlight } = m;
  const { tags: t } = highlight;
  const style = language.HighlightStyle.define([
    { tag: [t.keyword, t.controlKeyword, t.definitionKeyword, t.moduleKeyword, t.operatorKeyword], color: "#1e2a78", fontWeight: "600" },
    { tag: [t.string, t.special(t.string)], color: "#0e7e7b" },
    { tag: [t.number, t.bool, t.null], color: "#1f6fb2" },
    { tag: [t.comment, t.lineComment, t.docString], color: "#6b7586", fontStyle: "italic" },
    { tag: [t.function(t.definition(t.variableName)), t.definition(t.className)], color: "#0e1726", fontWeight: "700" },
    { tag: [t.function(t.variableName), t.function(t.propertyName)], color: "#1f6fb2" },
    { tag: [t.self, t.atom], color: "#7a3fb0" },
    { tag: t.invalid, color: "#d2491d" },
  ]);
  const theme = V.EditorView.theme({
    "&": { fontSize: "14px", border: "1px solid #d3dae5", borderRadius: "10px", background: "#fbfcfd" },
    "&.cm-focused": { outline: "2px solid #1e2a78", outlineOffset: "1px" },
    ".cm-scroller": { fontFamily: "ui-monospace, 'SF Mono', Menlo, Consolas, monospace", lineHeight: "1.55",
                      minHeight: `${(opts.minLines || 18) * 1.55}em`, maxHeight: "36em" },
    ".cm-gutters": { background: "#f2f4f7", color: "#8a94a6", border: "none", borderRadius: "10px 0 0 10px" },
    ".cm-activeLine": { background: "rgba(31,111,178,.06)" },
    ".cm-activeLineGutter": { background: "#e8f1fa", color: "#1e2a78" },
    ".cm-selectionBackground, &.cm-focused .cm-selectionBackground": { background: "#cfe3f5 !important" },
    ".cm-matchingBracket": { background: "#e3f5f4", outline: "1px solid #12a3a0" },
  });
  const keys = V.keymap.of([commands.indentWithTab]);
  const host = document.createElement("div");
  host.className = "code-editor";
  // Ctrl/Cmd+Enter runs. Caught on the container before CodeMirror's own keymap (which inserts a blank line);
  // importing @codemirror/state for Prec would load a second copy of CodeMirror's core and break the editor.
  host.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && opts.onRun) { e.preventDefault(); e.stopPropagation(); opts.onRun(); }
  }, true);
  textarea.after(host);
  textarea.hidden = true;
  const editor = new cm.EditorView({
    doc: textarea.value,
    extensions: [keys, cm.basicSetup, python.python(), language.syntaxHighlighting(style), theme,
      V.EditorView.updateListener.of((u) => { if (u.docChanged) { textarea.value = editor.state.doc.toString(); opts.onChange?.(); } })],
    parent: host,
  });
  host.setAttribute("aria-label", textarea.getAttribute("aria-label") || "Code editor");
  const api = {
    get value() { return editor.state.doc.toString(); },
    set value(v) { editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: v } }); },
    focus: () => editor.focus(),
    rich: true,
    view: editor,
  };
  host.studyEditor = api;   // lets tests (and the browser console) reach the editor
  return api;
}
