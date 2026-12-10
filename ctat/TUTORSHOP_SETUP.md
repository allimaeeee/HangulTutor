# Manual Tutorshop setup (Korean-Tutor package)

All three files to upload are in this folder (`ctat/`).

1. **Graph.** Right-click `FinalBRDs` > Upload file > `speech_level1_batch.brd`.
   (Or open `FinalBRDs/speech_level1.brd` in the text editor, select all, paste the contents of `speech_level1_batch.brd`, save.)
   Regenerate it any time with `python3 ctat/build_speech_brd.py`.
2. **Scripts.** Right-click `HTML/Assets` > Upload file, once for each:
   `hangul_recorder.js` and `hangul_speech_level1_page.js`.
3. **Interface copy** `HTML/hangul_speech_level1.html` (right-click > Open in text editor):
   - **Add `ctatloader.js` after `ctat.min.js`:**
     ```html
     <script src="https://cdn.ctat.cs.cmu.edu/releases/current/ctatloader.js"></script>
     ```
     Without it `CTATCommShell.commShell` is never created, so `gradeSAI` is never reachable: the page falls
     through to its own preview path, the graph grades nothing and nothing is logged. The interface still looks
     like it works, which makes this easy to miss. Check it in the console: `CTATCommShell.commShell` must not be null.
   - **Add the Done button and the skill bar.** The page calls `gradeSAI("done", ...)`, and the skill window is
     what draws the KCs that the `pass` edges carry:
     ```html
     <div id="done" class="CTATDoneButton" tabindex="0"></div>
     <div id="skills" class="CTATSkillWindow"></div>
     ```
   - Replace `<script src="Assets/hangul_level1.js" defer></script>` with
     ```html
     <script src="Assets/hangul_recorder.js"></script>
     <script src="Assets/hangul_speech_level1_page.js" defer></script>
     ```
   - After the `word5_accuracy` input line, before the closing `</div>` of `#app`, add:
     ```html
     <input type="text" id="word1_junction" class="CTATTextInput" style="display:none"><input type="text" id="word2_junction" class="CTATTextInput" style="display:none"><input type="text" id="word3_junction" class="CTATTextInput" style="display:none"><input type="text" id="word4_junction" class="CTATTextInput" style="display:none"><input type="text" id="word5_junction" class="CTATTextInput" style="display:none">
     <input type="text" id="word1_skip" class="CTATTextInput" style="display:none"><input type="text" id="word2_skip" class="CTATTextInput" style="display:none"><input type="text" id="word3_skip" class="CTATTextInput" style="display:none"><input type="text" id="word4_skip" class="CTATTextInput" style="display:none"><input type="text" id="word5_skip" class="CTATTextInput" style="display:none">
     ```
   - Save. `hangul_level1.js` and `hangul_level1_v2.html` stay untouched. `hangul_level1.js` is a separate,
     older implementation of this screen: it reconstructs the failure category from the English feedback text
     and applies its own pass threshold, instead of using the `error_category` and `passed` the service
     already returns. The speech page should load the two scripts above, not that one.
4. **Open the graph with the interface** `hangul_speech_level1.html`. Test without a microphone or server by adding `?mock=1`
   to the interface URL (items 1, 3, 5 pass; 2, 4 send `fail:vowel`). Real use needs `?server=https://<your https service>`.
5. **Telemetry is not graded.** The hidden `_response_ms` / `_accuracy` / `_junction` components have no edges in the
   graph. `hangul_recorder.js` sends them with `CTAT_LOG`, which calls
   `processComponentAction(sai, DO_NOT_TUTOR, true)`: still logged to DataShop as an `ATTEMPT`, never traced.
   Do **not** switch them back to `gradeSAI`. Traced, each one is an unmatched action graded as an error and charged
   against whatever skills the current links carry - 15 bogus errors per batch, and a skill model that moves the wrong
   way. Measured on a clean session: `word1 = pass` lifts ㄱ and ㅏ from 30% to 66%, and one traced `word1_accuracy`
   then dropped ㄱ to 50.8% and ㅑ to 26.8%. There is no `data-ctat-tutor` attribute in this CTAT build to do it
   per component (`data-ctat-purpose` is drag-and-drop only), so it has to be done at the call.
6. **Skip.** `build_speech_brd.py` emits a `skip` edge per item alongside `pass` and the five `fail:` edges.
   It advances like a pass but carries no skills, so a skipped item earns no KC credit and does not lift the
   skill bar. Without that edge a `skip` is an unmatched action and the student is stuck on the item.
   The page shows **I can't say this one** once recording starts; it calls `HangulRecorder.skip()`, which marks the
   item and, at the end of the batch, reports `skip` on `word<i>_skip` instead of `pass`/`fail:` on `word<i>`.
   The separate selection is load-bearing. CTAT attributes skill credit per **step**, not per traversed link, so a
   skip edge sharing the `word<i>` selection is credited with that step's skills even though the edge itself carries
   none - measured on a clean session, a lone `word2 = skip` lifted ㄱ and ㅑ from 30% to 66%. On its own selection,
   with no skills anywhere on it, it credits nothing, the same way the `done` step does.
7. **Connection guard.** The page will not let a student start unless `window.HangulCtatReady()` is true (it waits up
   to 10 s). If `ctatloader.js` cannot be fetched the student sees "This page is not connected to the tutor" instead of
   recording a whole batch that goes nowhere. `window.HangulCtatMissing()` reports the same failure after the fact, and
   the end-of-batch panel says so. `?mock=1` skips the guard.
