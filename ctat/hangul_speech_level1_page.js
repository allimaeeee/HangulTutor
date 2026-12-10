/* Page glue for HTML/hangul_speech_level1.html. Load AFTER hangul_recorder.js.
 * Flow: Start recording -> say word 1 -> Next word -> ... -> last Next word uploads the batch -> feedback -> "done" step.
 * URL options: ?mock=1 (no microphone/server, canned results), ?server=https://host (analysis service).
 * ITEMS must match ctat/build_speech_brd.py (word1..word5 in the behavior graph). */
(function () {
  const ITEMS = ["가", "갸", "리", "여", "시"];
  const $ = (id) => document.getElementById(id);
  const q = new URLSearchParams(location.search);
  const config = {};
  if (q.get("server")) config.server = q.get("server");
  if (q.get("mock") === "1") config.mock = true;
  let rec = null;

  function sendDone() {
    const sh = window.CTATCommShell && window.CTATCommShell.commShell;
    if (sh && typeof sh.gradeSAI === "function") sh.gradeSAI("done", "ButtonPressed", "-1");
  }
  function show() {
    const i = rec ? Math.min(rec.index, ITEMS.length - 1) : 0;
    $("progress").textContent = "Word " + (i + 1) + " of " + ITEMS.length;
    $("glyph").textContent = ITEMS[i];
  }
  function finished(result) {
    $("progress").textContent = "Batch complete";
    $("glyph").textContent = "🎉";
    $("btnRec").disabled = true;
    $("btnSkip").classList.add("hidden");
    $("status").textContent = window.HangulCtatMissing()
      ? "Your answers could not be sent to the tutor. Tell your teacher before you close this page."
      : window.HangulTelemetryMissing()
        ? "Your answers were graded, but some extra data could not be sent. Tell your teacher."
        : "";
    const box = $("result");
    box.className = result.passed ? "pass" : "retry"; box.style.display = "block";
    window.renderBatchFeedback(result, box);
    sendDone();
  }
  function failed(err) {                       // the batch always completes: report every item as fail:other, then done
    console.error(err);
    if (rec) rec.report({ ok: false });
    $("btnRec").disabled = true;
    // Say which of the two it was. "Could not reach" is almost always the scorer being asleep, wrongly
    // configured, or blocked by CORS; anything else came back from the scorer itself. The distinction is the
    // difference between a 30 s retry and a bug report, so don't hide it behind one generic sentence.
    const unreachable = err instanceof TypeError || /NetworkError|Failed to fetch|load failed/i.test(String(err && err.message));
    $("status").textContent = unreachable
      ? "Could not reach the pronunciation server. Wait about 30 seconds and try again; if it keeps happening, tell your teacher."
      : "The server could not analyse your recording. Please tell your teacher.";
    console.error("[hangul] batch failed:", err);
    sendDone();
  }

  $("btnModel").classList.add("hidden"); $("btnSkip").classList.add("hidden"); $("mine").style.display = "none";
  $("iuqi").textContent = "Press Start, then say each word out loud. Press Next word after each one. You get feedback after the last word.";
  $("btnRec").textContent = "🎤 Start recording";
  $("btnSkip").textContent = "I can't say this one";
  show();

  // Refuse to start unless the behavior graph can actually be reached. Without ctatloader.js the recorder's sends
  // fall through to console.log and the student would finish the batch, see feedback, and have nothing recorded.
  async function requireCtat() {
    if (config.mock) return true;
    for (let i = 0; i < 20 && !window.HangulCtatReady(); i++) await new Promise((r) => setTimeout(r, 500));
    if (window.HangulCtatReady()) return true;
    $("btnRec").disabled = true; $("btnSkip").classList.add("hidden");
    $("status").textContent = "This page is not connected to the tutor, so your work could not be recorded. " +
      "Reload the page; if it keeps happening, tell your teacher.";
    return false;
  }
  const ctatOk = requireCtat();
  // CFG is only merged when a recorder is constructed, i.e. on Start, so read the default straight from the
  // recorder. Free-tier Render takes ~30 s to wake; doing this at page load buys that time back.
  const scorer = config.server || window.HangulDefaultServer;
  if (!config.mock && scorer) fetch(scorer + "/health", { cache: "no-store" }).catch(() => {});

  async function advance(how) {               // how: "next" | "skip" - both move to the next item, or end the batch
    const last = rec.index === ITEMS.length - 1;
    if (last) { $("btnRec").disabled = true; $("btnSkip").disabled = true; $("status").textContent = "Checking your pronunciation..."; }
    try { await (how === "skip" ? rec.skip() : rec.next()); } catch (e) { failed(e); return; }
    if (!last) show();
  }

  $("btnRec").onclick = async () => {
    const btn = $("btnRec");
    if (!rec) {
      if (!(await ctatOk)) return;
      rec = new window.HangulRecorder(ITEMS, { config, onResult: finished });
      btn.disabled = true;
      try { await rec.start(); }
      catch (e) { rec = null; btn.disabled = false; $("status").textContent = "The microphone is not available (" + (e && e.name) + "). Allow microphone access for this page and reload."; return; }
      btn.disabled = false; btn.textContent = "Next word ▶"; show();
      $("btnSkip").classList.remove("hidden");
      $("status").textContent = "Recording... say the word, then press Next word.";
      return;
    }
    await advance("next");
  };
  $("btnSkip").onclick = async () => { if (rec) await advance("skip"); };
})();
