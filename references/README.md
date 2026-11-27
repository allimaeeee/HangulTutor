# Reference recordings

Drop native-speaker WAVs here and list them in `manifest.json`. Anything not listed falls back to the synthesiser.

```json
{ "entries": {
    "a":   [ {"file": "a_f1.wav",   "speaker": "F1", "source": "own recording", "license": "CC0"} ],
    "kʰa": [ {"file": "kha_f1.wav", "speaker": "F1",
              "segments": [["kʰ", 0.00, 0.11], ["a", 0.11, 0.42]]} ]
} }
```

- Key = the IPA string exactly as the tutor sends it (after normalisation: `/ /`, `.` and tie bars are ignored).
- Give **one entry per speaker**; the closest speaker (by voice size) wins, so include at least one male and one female.
- Multi-sound recordings need `segments` (token, start s, end s). Check them in Praat/Audacity.
- Record 16 kHz+ mono, quiet room, ~0.3 s of silence either side, consonants followed by the vowel the tutor teaches.
- `"use": false` on an entry keeps it in the manifest but out of scoring.
- Auto-import: `python3 tools/import_ohio_state.py` (vowels, CC BY-NC, needs `pypdf`) and
  `python3 tools/import_seeingspeech.py` (consonants).
- Auto-import of Seeing Speech sounds: `python3 tools/import_seeingspeech.py` (see its docstring for what is and isn't covered).
- Candidate sources: record Korean-speaking volunteers (best), or the Ohio State Korean IPA charts
  (https://ielp.ehe.osu.edu/files/2022/08/Korean_IPA.pdf; CC BY-NC) if non-commercial use applies.

- `needed_level1.txt`: the 90 Level-1 syllables that still have only synthetic references (from `tools/coverage.py --level1 --missing`).
- `recordings/` + `textgrids/`: written by `tools/import_recordings.py` (see ARCHITECTURE.md, "Getting more real recordings").
