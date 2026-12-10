/* HangulTutor recorder for a CTAT HTML tutor. CTAT_SEND() and CTAT_LOG() are verified against a live tutor
 * (CTAT current, TutorShop): outcomes trace, telemetry logs without tracing. Re-check both on a CTAT upgrade.
 *
 * Flow: [Start recording] -> student says item 1 -> [Next word] -> ... -> last [Next word] ends the batch -> upload ->
 * feedback shown ONLY now (end of batch) -> each item reported to the behavior graph, a fail being a hard fail.
 *
 * Student metrics per word (from the service): response_ms  = time from Start (or the previous Next) until speech began
 *                                              accuracy     = 0..1 similarity of the word to the reference
 *                         junction     = vocabulary word for ctat/hangul_tutor.nools (see junctionInput)
 */
(function (root) {
  const CFG = {
    // The deployed service. A TutorShop page is served over HTTPS, so the scorer must be HTTPS too.
    // Override for local development with ?server=http://localhost:8765 (localhost is exempt from the
    // secure-context rule). Free-tier Render spins down after ~15 min idle and takes ~30 s to wake, which
    // is why start() pings /warm as soon as recording begins.
    server: "https://hangultutor.onrender.com",
    mock: false,                              // true: no microphone, no server; returns canned results (see mockResponse)
    passOnly: "pass",                         // value the behavior graph's correct edges should expect
    selectionPrefix: "word",                  // CTAT component names: word1, word2, ... (+ word1_response_ms, word1_accuracy)
    action: "UpdateTextField",
  };

  // ---- report to CTAT. Behavior graph: edge 'pass' = correct; anything else (incl. 'fail:<category>') = incorrect => hard fail.
  // ctatReady() must be true before the student starts: if ctatloader.js did not load (CDN outage, network policy),
  // commShell is never created and every send below falls through to console.log. The batch would still show feedback,
  // so the student sees apparent success while the graph records nothing. The page must refuse to start in that case.
  let ctatMissed = false;                   // an OUTCOME (pass/skip/fail) never reached the tutor
  let telemetryMissed = false;              // only _response_ms / _accuracy / _junction was lost: DataShop is thinner,
                                            // but the student's answers were graded, so don't tell them to redo anything
  function ctatShell() {
    const shell = root.CTATCommShell && root.CTATCommShell.commShell;
    if (!shell) return null;
    return (typeof shell.gradeSAI === "function" || root.CTATSAI) ? shell : null;
  }
  function ctatReady() { return !!ctatShell(); }
  function ctatMissing() { return ctatMissed; }
  function telemetryMissing() { return telemetryMissed; }
  function CTAT_SEND(selection, input) {
    const shell = ctatShell();
    if (shell && typeof shell.gradeSAI === "function") shell.gradeSAI(selection, CFG.action, String(input));   // same call the old tutor uses
    else if (shell && root.CTATSAI) shell.processComponentAction(new root.CTATSAI(selection, CFG.action, String(input)));
    else { ctatMissed = true; console.log("[no CTAT] ", selection, "=", input); }
  }
  // ---- telemetry: logged to DataShop, NOT traced against the behavior graph.
  // _response_ms, _accuracy and _junction have no edges in the graph. Sent through gradeSAI they are traced as
  // student steps, graded as errors, and charged against whatever skills the current links carry: 15 bogus
  // incorrect actions per batch and a skill model that moves the wrong way (a correct item can end up below its
  // starting estimate). processComponentAction(sai, DO_NOT_TUTOR) takes CTAT's untutored path, which still calls
  // logSemanticEvent(..., "ATTEMPT", ...) but never reaches the tracer.
  function doNotTutor() {
    try { return root.CTAT.Component.Base.Tutorable.Options.TutorComponent.DO_NOT_TUTOR; } catch (e) { return false; }
  }
  // Never throws: report() sends telemetry before the outcomes, and an exception here would propagate out of
  // finish(), hit the page's catch, and report every item as fail:other - turning a passing batch into a failing one.
  function CTAT_LOG(selection, input) {
    try {
      const shell = ctatShell();
      if (!shell) { ctatMissed = true; console.log("[no CTAT] ", selection, "=", input); return; }
      if (root.CTATSAI && typeof shell.processComponentAction === "function") {
        shell.processComponentAction(new root.CTATSAI(selection, CFG.action, String(input)), doNotTutor(), true);
      } else {                                 // drop it rather than grade it as a step, but say so
        telemetryMissed = true;
        console.warn("[no untutored path] ", selection, "=", input);
      }
    } catch (e) {
      telemetryMissed = true;
      console.warn("[telemetry send failed] ", selection, "=", input, e);
    }
  }

  // ---- junction vocabulary for ctat/hangul_tutor.nools (StudentValues.input, reported as <word>_junction) ----------
  //   l | n | tap | moved   the rule sound was produced      spelled  said as spelled (missed rule / no rule word)
  //   r                      ㄹ as English /ɹ/                  lookalike  look-alike letter said (ㅊ as J ...)
  //   vowel:o | vowel:a      ㅓ (target_vowel ʌ) said as ㅗ / ㅏ                  choppy     syllables read one by one (no re-chunking)
  // The audio cannot separate a MISSED rule from an OVER-APPLIED R2 (both fail the rule token), so a failed R1/R2/R3 is
  // reported "spelled"; pass reported[i] ("n" or "spelled") in opts to override once the learner says which pattern they used.
  const RULE_SOUND = { R1: "l", R2: "n", R3: "moved", R7: "tap" };
  function junctionInput(w, reported) {
    const dx = w.diagnosis || [], rule = dx.find((d) => RULE_SOUND[d.kc] && d.layer === "rules" && d.kc !== "R7");
    if (w.passed) {                                        // expected sound of the first rule environment, else plain reading
      const env = (w.rule_environments || []).find((e) => RULE_SOUND[e.kc]);
      return env ? RULE_SOUND[env.kc] : "spelled";
    }
    if (rule) return reported || "spelled";
    if (dx.some((d) => d.kc === "R7")) return "r";
    const v = dx.find((d) => d.kc === "vowels" && d.target_vowel === "ʌ" && (d.heard_as === "o" || d.heard_as === "a"));   // ㅓ only
    if (v) return "vowel:" + v.heard_as;
    if (dx.some((d) => d.kc === "letters")) return "lookalike";
    if (dx.some((d) => d.kc === "rechunk")) return "choppy";
    return "";
  }

  // Same shape as POST /analyze. Odd items pass, even items fail (accuracy 0.42, with tips), so both paths get exercised.
  function mockResponse(targets, clicks) {
    const words = targets.map((t, i) => {
      const pass = i % 2 === 0, prev = i ? clicks[i - 1] : 0;
      const resp = Math.max(0, Math.round((clicks[i] || prev + 2000) - prev - 1200));
      return { ipa: t, score: pass ? 0.81 : 0.42, accuracy: pass ? 0.81 : 0.42, passed: pass, response_ms: resp, error_category: pass ? null : "vowel",
               feedback: pass ? [] : ["Good: your ㅋ was right.", "The vowel came out like ㅏ, but the target is ㅓ. To make ㅓ, open your mouth about halfway and relax your lips (don't round them).", "Listen to the example again, then try once more."],
               diagnosis: pass ? [] : [{ kc: "vowels", layer: "letters", error_type: "vowel_or_l_substitution", response: "contrast+cue" }],
               drills: pass ? [] : [{ kind: "contrast", type: "vowel", items: [{ text: "어", note: "target" }, { text: "아", note: "what you said" }] }] };
    });
    return { ok: true, overall_score: 0.6, passed: words.every((w) => w.passed), pass_threshold: 0.3, warnings: [], words,
             summary: words.map((w) => ({ target: w.ipa, response_ms: w.response_ms, accuracy: w.accuracy, passed: w.passed,
                                         error_category: w.error_category })) };
  }

  class HangulRecorder {
    constructor(targets, opts = {}) {
      Object.assign(CFG, opts.config || {});
      this.targets = targets;                 // Hangul and/or IPA strings, one per item, in tutor order
      this.hintLevel = opts.hintLevel || 1;   // attempt number (int, or one per item): 1 = cue only, >=2 = explain the rule
      this.reported = opts.reported || [];     // optional per item: what the learner says they did at an R1/R2 junction ("n" | "spelled")
      this.onResult = opts.onResult || (() => {});
      this.clicks = []; this.chunks = []; this.index = 0;
      this.skipped = new Set();               // items the learner gave up on; reported as 'skip', not as a failure
    }
    async start() {
      if (CFG.mock) { this.t0 = performance.now(); return; }
      fetch(CFG.server + "/warm", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ targets: this.targets }) }).catch(() => {});   // load references while the student speaks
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
    skip() {                                   // "I can't say this one": advance, and report 'skip' for this item
      this.skipped.add(this.index);            // the graph's skip edge advances but carries no skills, so no KC credit
      return this.next();
    }
    async finish() {
      if (CFG.mock) { const m = mockResponse(this.targets, this.clicks); this.report(m); this.onResult(m); return m; }
      const stopped = new Promise((r) => (this.rec.onstop = r));
      this.rec.stop(); this.stream.getTracks().forEach((t) => t.stop()); await stopped;
      const blob = new Blob(this.chunks, { type: this.rec.mimeType });
      this.recordingUrl = URL.createObjectURL(blob);          // lets the feedback replay the student's own attempt
      const b64 = await new Promise((res) => { const f = new FileReader(); f.onload = () => res(f.result.split(",")[1]); f.readAsDataURL(blob); });
      const resp = await fetch(CFG.server + "/analyze", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio_b64: b64, targets: this.targets, next_click_ms: this.clicks, hint_level: this.hintLevel }),
      });
      const result = await resp.json();
      result.recording_url = this.recordingUrl;
      this.report(result);
      this.onResult(result);                   // show feedback NOW (end of batch), not before
      return result;
    }
    report(result) {
      if (!result.ok) {                        // unusable recording: every item is a fail, retry the batch
        this.targets.forEach((_, i) => {
          const n = CFG.selectionPrefix + (i + 1);
          if (this.skipped.has(i)) CTAT_SEND(n + "_skip", "skip");
          else CTAT_SEND(n, "fail:other");
        });
        return;
      }
      result.summary.forEach((w, i) => {
        const n = CFG.selectionPrefix + (i + 1);
        CTAT_LOG(n + "_response_ms", w.response_ms == null ? "" : w.response_ms);
        CTAT_LOG(n + "_accuracy", w.accuracy == null ? "" : w.accuracy);
        // hard fail, no partial credit; the category (aspiration | pitch | vowel | voicing | other) picks the graph's buggy edge
        CTAT_LOG(n + "_junction", junctionInput((result.words || [])[i] || { passed: w.passed }, this.reported[i]));
        // a skipped item reports on its own selection, which carries no skills, so skipping earns no KC credit
        if (this.skipped.has(i)) CTAT_SEND(n + "_skip", "skip");
        else CTAT_SEND(n, w.passed ? CFG.passOnly : "fail:" + (w.error_category || "other"));
      });
    }
  }
  root.HangulRecorder = HangulRecorder; root.HangulJunctionInput = junctionInput; root.HangulMockResponse = mockResponse;
  root.HangulCtatReady = ctatReady; root.HangulCtatMissing = ctatMissing; root.HangulTelemetryMissing = telemetryMissing;
  root.HangulDefaultServer = CFG.server;   // so the page can warm the scorer before a recorder exists
  // ---- attempt-next-to-target feedback --------------------------------------------------------------------------
  // Per item: text feedback, then "You" and "Example" rows (play button + waveform on one shared time axis, sound
  // boundaries labelled in Hangul, sounds that missed tinted), and "Play both" (you, then the example).
  // Spectrograms are deliberately NOT shown: they confuse beginners. Waveforms are enough for length/timing.
  let current;                                              // only one clip plays at a time
  function playClip(src, from, to, done) {
    if (current) current.pause();
    const a = (current = new Audio(src));
    const go = () => { a.currentTime = from || 0; a.play(); };
    a.readyState >= 1 ? go() : a.addEventListener("loadedmetadata", go, { once: true });
    if (to != null) a.addEventListener("timeupdate", () => { if (a.currentTime >= to) { a.pause(); done && done(); } });
    a.addEventListener("ended", () => done && done());
  }
  function drawStrip(cv, vis, tokens, maxDur) {
    const g = cv.getContext("2d"), W = cv.width, H = cv.height, mid = H / 2 + 6, X = (s) => (s / maxDur) * W;
    g.clearRect(0, 0, W, H);
    const fr = (vis.token_frames || []), sec = (f) => (f * vis.hop_ms) / 1000;
    fr.forEach((t, k) => {
      if (tokens && tokens[k] && !tokens[k].ok) { g.fillStyle = "rgba(220,60,60,.15)"; g.fillRect(X(sec(t.start)), 0, X(sec(t.end)) - X(sec(t.start)), H); }
    });
    const wf = vis.waveform, n = wf.max.length;
    g.fillStyle = "#3b6fb6";
    for (let i = 0; i < n; i++) {
      const x = X((i / n) * vis.duration_s), top = mid - wf.max[i] * (H / 2 - 8), bot = mid - wf.min[i] * (H / 2 - 8);
      g.fillRect(x, top, Math.max(1, W / n / (maxDur / vis.duration_s)), Math.max(1, bot - top));
    }
    g.strokeStyle = "#999"; g.fillStyle = "#333"; g.font = "13px sans-serif"; g.setLineDash([3, 3]);
    fr.forEach((t) => {
      const x = X(sec(t.start)); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke();
      g.fillText(t.label || "", x + 3, 12);
    });
    g.setLineDash([]);
  }
  // CTA drills: "contrast" = play the items one after the other (look-alike letters, vowel combinations, R1 vs R2 pairs);
  // "reread" = say the whole word again as one smooth word (re-chunking), with the reference length as the time to beat.
  function drillHtml(w, i) {
    return (w.drills || []).map((d, k) => d.kind === "contrast"
      ? `<div style="margin:4px 0">Compare: ` + d.items.map((it, j) =>
          `<button data-drill="${i}.${k}.${j}">▶ ${it.text}</button> <small>${it.note || ""}</small>`).join(" ") + `</div>`
      : `<div style="margin:4px 0">Say <b>${d.text}</b> again as one word${d.target_ms ? ` in about ${(d.target_ms / 1000).toFixed(1)} s` : ""}.</div>`).join("");
  }
  root.renderBatchFeedback = function (result, el) {
    if (!result.ok) { el.textContent = result.warnings.map((w) => w.msg).join(" "); return; }
    el.innerHTML = result.words.map((w, i) => {
      const tm = w.timing || {}, vis = w.visuals;
      const mine = result.recording_url && tm.onset_ms_abs != null
        ? { src: result.recording_url, from: Math.max(0, tm.onset_ms_abs - 150) / 1000,
            to: (tm.onset_ms_abs + (tm.speech_ms || 0) + ((tm.pauses || {}).total_ms || 0) + 150) / 1000 } : null;
      const ref = CFG.mock ? null : `${CFG.server}/reference?ipa=${encodeURIComponent(w.ipa)}`;
      const row = (who, can) => `<div style="display:flex;gap:8px;align-items:center"><button data-i="${i}" data-who="${who}"${can ? "" : " disabled"}>▶ ${who === "me" ? "You" : "Example"}</button>` +
        (vis ? `<canvas data-strip="${who}" data-i="${i}" width="420" height="64"></canvas>` : "") + `</div>`;
      return `<div style="margin:14px 0"><b>${i + 1}. ${w.ipa}</b> ` +
        `time before speaking ${w.response_ms == null ? "n/a" : (w.response_ms / 1000).toFixed(1) + " s"} · ${w.passed ? "✔ pass" : "✘ fail"}` +
        `<ul>${(w.feedback || []).map((f) => `<li>${f}</li>`).join("")}</ul>` + drillHtml(w, i) +
        row("me", mine) + row("ref", ref) +
        `<button data-i="${i}" data-who="both"${mine && ref ? "" : " disabled"}>▶ You, then Example</button></div>`;
    }).join("");
    result.words.forEach((w, i) => {
      if (!w.visuals) return;
      const max = Math.max(w.visuals.student.duration_s, w.visuals.reference.duration_s);
      el.querySelectorAll(`canvas[data-i="${i}"]`).forEach((cv) => {
        const me = cv.dataset.strip === "me";
        drawStrip(cv, me ? w.visuals.student : w.visuals.reference, me ? w.tokens : null, max);
      });
    });
    el.onclick = (e) => {
      const dr = e.target.closest("button[data-drill]");
      if (dr) {                                                 // contrast item: play that syllable/word's reference
        const [wi, k, j] = dr.dataset.drill.split(".").map(Number);
        if (!CFG.mock) playClip(`${CFG.server}/reference?ipa=${encodeURIComponent(result.words[wi].drills[k].items[j].text)}`);
        return;
      }
      const b = e.target.closest("button[data-who]"); if (!b) return;
      const w = result.words[+b.dataset.i], tm = w.timing || {};
      const mine = () => ({ src: result.recording_url, from: Math.max(0, tm.onset_ms_abs - 150) / 1000,
        to: (tm.onset_ms_abs + (tm.speech_ms || 0) + ((tm.pauses || {}).total_ms || 0) + 150) / 1000 });
      const ref = `${CFG.server}/reference?ipa=${encodeURIComponent(w.ipa)}`;
      const m = mine();
      if (b.dataset.who === "me") playClip(m.src, m.from, m.to);
      else if (b.dataset.who === "ref") playClip(ref);
      else playClip(m.src, m.from, m.to, () => playClip(ref));
    };
  };
})(window);
