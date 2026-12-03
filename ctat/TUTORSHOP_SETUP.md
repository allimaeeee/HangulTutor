# Manual Tutorshop setup (Korean-Tutor package)

All three files to upload are in this folder (`ctat/`).

1. **Graph.** Right-click `FinalBRDs` > Upload file > `speech_level1_batch.brd`.
   (Or open `FinalBRDs/speech_level1.brd` in the text editor, select all, paste the contents of `speech_level1_batch.brd`, save.)
   Regenerate it any time with `python3 ctat/build_speech_brd.py`.
2. **Scripts.** Right-click `HTML/Assets` > Upload file, once for each:
   `hangul_recorder.js` and `hangul_speech_level1_page.js`.
3. **Interface copy** `HTML/hangul_speech_level1.html` (right-click > Open in text editor):
   - Replace `<script src="Assets/hangul_level1.js" defer></script>` with
     ```html
     <script src="Assets/hangul_recorder.js"></script>
     <script src="Assets/hangul_speech_level1_page.js" defer></script>
     ```
   - After the `word5_accuracy` input line, before the closing `</div>` of `#app`, add:
     ```html
     <input type="text" id="word1_junction" class="CTATTextInput" style="display:none"><input type="text" id="word2_junction" class="CTATTextInput" style="display:none"><input type="text" id="word3_junction" class="CTATTextInput" style="display:none"><input type="text" id="word4_junction" class="CTATTextInput" style="display:none"><input type="text" id="word5_junction" class="CTATTextInput" style="display:none">
     ```
   - Save. `hangul_level1.js` and `hangul_level1_v2.html` stay untouched.
4. **Open the graph with the interface** `hangul_speech_level1.html`. Test without a microphone or server by adding `?mock=1`
   to the interface URL (items 1, 3, 5 pass; 2, 4 send `fail:vowel`). Real use needs `?server=https://<your https service>`.
5. **Check on first test:** hidden `_response_ms` / `_accuracy` / `_junction` updates may be graded as steps with no edge
   in the graph; if so, mark them as non-graded or add matching edges.
