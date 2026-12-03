/* HangulTutor recorder for a CTAT HTML tutor.  UNTESTED against a live CTAT tutor: check CTAT_SEND() against your CTAT version.
 *
 * Flow: [Start recording] -> student says item 1 -> [Next word] -> ... -> last [Next word] ends the batch -> upload ->
 * feedback shown ONLY now (end of batch) -> each item reported to the behavior graph, a fail being a hard fail.
 *
 * Student metrics per word (from the service): response_ms  = time from Start (or the previous Next) until speech began
 *                                              accuracy     = 0..1 similarity of the word to the reference
 */
(function (root) {
  const CFG = {
    server: "http://localhost:8765",          // hangultutor.server; needs HTTPS (or localhost) for the microphone
    mock: false,                              // true: no microphone, no server; returns canned results (see mockResponse)
    passOnly: "pass",                         // value the behavior graph's correct edges should expect
    selectionPrefix: "word",                  // CTAT component names: word1, word2, ... (+ word1_response_ms, word1_accuracy)
    action: "UpdateTextField",
  };

  // ---- report to CTAT. Behavior graph: edge 'pass' = correct; anything else (incl. 'fail') = incorrect => hard fail.
  function CTAT_SEND(selection, input) {
    const shell = root.CTATCommShell && root.CTATCommShell.commShell;
    if (shell && root.CTATSAI) {
      shell.processComponentAction(new root.CTATSAI(selection, CFG.action, String(input)));
    } else console.log("[no CTAT] ", selection, "=", input);
  }

  // Same shape as POST /analyze. Odd items pass, even items fail (accuracy 0.42, with tips), so both paths get exercised.
  function mockResponse(targets, clicks) {
    const words = targets.map((t, i) => {
      const pass = i % 2 === 0, prev = i ? clicks[i - 1] : 0;
      const resp = Math.max(0, Math.round((clicks[i] || prev + 2000) - prev - 1200));
      return { ipa: t, score: pass ? 0.81 : 0.42, accuracy: pass ? 0.81 : 0.42, passed: pass, response_ms: resp,
               feedback: pass ? [] : ["/ʌ/: mouth too closed; open a little more (like 'uh' in 'cut')"] };
    });
    return { ok: true, overall_score: 0.6, passed: words.every((w) => w.passed), pass_threshold: 0.6, warnings: [], words,
             summary: words.map((w) => ({ target: w.ipa, response_ms: w.response_ms, accuracy: w.accuracy, passed: w.passed })) };
  }

  class HangulRecorder {
    constructor(targets, opts = {}) {
      Object.assign(CFG, opts.config || {});
      this.targets = targets;                 // Hangul and/or IPA strings, one per item, in tutor order
      this.onResult = opts.onResult || (() => {});
      this.clicks = []; this.chunks = []; this.index = 0;
    }
    async start() {
      if (CFG.mock) { this.t0 = performance.now(); return; }
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      this.rec = new MediaRecorder(this.stream);
      this.rec.ondataavailable = (e) => this.chunks.push(e.data);
      this.rec.start(); this.t0 = performance.now();
    }
    next() {                                   // the CTAT "Next word" button
      this.clicks.push(Math.round(performance.now() - this.t0));
      this.index += 1;
      if (this.index >= this.targets.length) return this.finish();
      return null;
    }
    async finish() {
      if (CFG.mock) { const m = mockResponse(this.targets, this.clicks); this.report(m); this.onResult(m); return m; }
      const stopped = new Promise((r) => (this.rec.onstop = r));
      this.rec.stop(); this.stream.getTracks().forEach((t) => t.stop()); await stopped;
      const blob = new Blob(this.chunks, { type: this.rec.mimeType });
      const b64 = await new Promise((res) => { const f = new FileReader(); f.onload = () => res(f.result.split(",")[1]); f.readAsDataURL(blob); });
      const resp = await fetch(CFG.server + "/analyze", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio_b64: b64, targets: this.targets, next_click_ms: this.clicks }),
      });
      const result = await resp.json();
      this.report(result);
      this.onResult(result);                   // show feedback NOW (end of batch), not before
      return result;
    }
    report(result) {
      if (!result.ok) {                        // unusable recording: every item is a fail, retry the batch
        this.targets.forEach((_, i) => CTAT_SEND(CFG.selectionPrefix + (i + 1), "fail"));
        return;
      }
      result.summary.forEach((w, i) => {
        const n = CFG.selectionPrefix + (i + 1);
        CTAT_SEND(n + "_response_ms", w.response_ms == null ? "" : w.response_ms);
        CTAT_SEND(n + "_accuracy", w.accuracy == null ? "" : w.accuracy);
        CTAT_SEND(n, w.passed ? CFG.passOnly : "fail");     // hard fail: no partial credit
      });
    }
  }
  root.HangulRecorder = HangulRecorder; root.HangulMockResponse = mockResponse;
  root.renderBatchFeedback = function (result, el) {
    if (!result.ok) { el.textContent = result.warnings.map((w) => w.msg).join(" "); return; }
    el.innerHTML = result.words.map((w, i) =>
      `<div><b>${i + 1}. ${w.ipa}</b> accuracy ${(w.accuracy * 100).toFixed(0)}% · ` +
      `time before speaking ${w.response_ms == null ? "n/a" : (w.response_ms / 1000).toFixed(1) + " s"} · ` +
      `${w.passed ? "✔ pass" : "✘ fail"}` +
      `<ul>${(w.feedback || []).map((f) => `<li>${f}</li>`).join("")}</ul>` +
      `<audio controls ${CFG.mock ? "" : `src="${CFG.server}/reference?ipa=${encodeURIComponent(w.ipa)}"`}></audio></div>`).join("");
  };
})(window);
