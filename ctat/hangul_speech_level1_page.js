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
    $("status").textContent = "";
    const box = $("result");
    box.className = result.passed ? "pass" : "retry"; box.style.display = "block";
    window.renderBatchFeedback(result, box);
    sendDone();
  }
  function failed(err) {                       // the batch always completes: report every item as fail:other, then done
    console.error(err);
    if (rec) rec.report({ ok: false });
    $("btnRec").disabled = true;
    $("status").textContent = "Something went wrong analysing your recording. Please tell your teacher.";
    sendDone();
  }

  $("btnModel").classList.add("hidden"); $("btnSkip").classList.add("hidden"); $("mine").style.display = "none";
  $("iuqi").textContent = "Press Start, then say each word out loud. Press Next word after each one. You get feedback after the last word.";
  $("btnRec").textContent = "🎤 Start recording";
  show();

  $("btnRec").onclick = async () => {
    const btn = $("btnRec");
    if (!rec) {
      rec = new window.HangulRecorder(ITEMS, { config, onResult: finished });
      btn.disabled = true;
      try { await rec.start(); }
      catch (e) { rec = null; btn.disabled = false; $("status").textContent = "The microphone is not available (" + (e && e.name) + "). Allow microphone access for this page and reload."; return; }
      btn.disabled = false; btn.textContent = "Next word ▶"; show();
      $("status").textContent = "Recording... say the word, then press Next word.";
      return;
    }
    const last = rec.index === ITEMS.length - 1;
    if (last) { btn.disabled = true; $("status").textContent = "Checking your pronunciation..."; }
    try { await rec.next(); } catch (e) { failed(e); return; }
    if (!last) show();
  };
})();
