# Hangul pronunciation analysis: architecture

Extends the workflow sketched in `recordinganalysis.py`.

## Data flow

```
CTAT tutor (browser)                         Python analysis service
────────────────────                         ───────────────────────
Record pressed  ─ MediaRecorder ─┐
"Next" clicked  ─ timestamps ────┼─ POST /analyze ─►  audio.decode  (webm/wav → mono 16 kHz)
targets: ["kʰa","a","ɯ"] ────────┘   {audio_b64,        │
                                      targets,          ▼
                                      next_click_ms}  quality gate (silent / clipped / noisy)
                                                        │
                                                        ▼
                                      segment into items (click times; else silence gaps)
                                                        │   one segment per target
                                                        ▼
        ┌─────────────── per item ───────────────────────────────────────────┐
        │ ipa.tokenize("kʰa") → [kʰ, a]    (1 token = single sound, n = multi)│
        │ ReferenceStore.get_all() → clips (recorded > concatenated > synth)  │
        │ features.extract(student) / (reference): envelope, spectrogram,     │
        │        MFCC, voicing/f0, LPC formants F1–F3, spectral centroid      │
        │ compare.dtw(ref, student)  → frame alignment                        │
        │ reference token spans ──► student token spans (forced alignment)    │
        │ compare.compare_token() for each token → metrics, score, feedback   │
        └─────────────────────────────────────────────────────────────────────┘
                                                        │
 feedback UI ◄─ JSON: scores, pass/fail, per-token metrics, hints, timing, ◄────┘
 (score + student clip + reference clip + waveform/spectrogram/formant arrays)
```

Modules (`hangultutor/`): `ipa` (tokeniser, inventory, seed formants) · `audio` · `features` · `reference` ·
`synth` · `compare` · `pipeline` (`analyze()`) · `server` (HTTP) · `__main__` (CLI) · `config` (every tunable number).

## Single vs. multiple IPA sounds

`tokenize()` splits the target into phonemes, keeping diacritics (`kʰ`, `k͈`, `tɕʰ`, `t͈ɕ`, `ː`) with their base.
One token → scored on its own. Several tokens → the whole item is aligned once with DTW, and the reference's known
token boundaries are projected onto the student recording, so each sound gets its own score and its own feedback
("/kʰ/: add more breath"). Item score = mean of token scores. An item passes only if the mean ≥ `pass_threshold` **and**
no token has a critical metric (formant, VOT, centroid) below `critical_metric_floor`.
Multiple *items* in one recording are split by the "next" click times (or by silence if none are sent).

## The three comparisons you asked for

| Technique | What is computed | Used for |
|---|---|---|
| **Waveform** | Amplitude envelope (RMS dB, relative to the utterance peak), compared after DTW warping; token and item duration; time to first valid F1 | timing/“how long it took”, burst vs. sustained shape, onset latency |
| **Spectrogram** | MFCCs of the log-mel spectrogram, DTW cost over the token; spectral centroid of burst/frication; VOT (burst → voicing onset) | consonant place, aspirated/plain/tense, fricatives |
| **Formants** | LPC F1/F2 (F3 for normalisation) at the token's steady centre, distance in **Bark** | vowels, glides, liquids, which vowel it sounded like |

Raw sample-by-sample waveform comparison is deliberately *not* used: two correct pronunciations never match
sample-for-sample (pitch, phase, loudness). The raw waveform is returned for display only.

**Speaker normalisation.** Children, women and men have different formant ranges. Student F1/F2 are divided by the
ratio of the student's median F3 to the reference's (clipped 0.8–1.5), and two reference voices (male, female) are
tried, keeping the best match.

**Word/series workflow from `recordinganalysis.py`:** the "next" timestamps give per-item `item_ms`; `timing` reports
speech duration vs. reference, onset latency, and first-formant onset; pass margins live in `Config`.

## Longer utterances: CVC words, final consonants, sentences

- A target may be any IPA string: `a`, `kʰa`, `pap̚`, or a sentence such as `tɕʰʌ.ma kʰɯ.ɾa, san!`
  (spaces, punctuation and `.` are ignored; `ː` marks length).
- **Final (coda) stops** are written unreleased, `k̚ t̚ p̚`. They have no burst to measure, so they are aligned and
  reported but **not scored** (`score: null`).
- **Lenis vs. aspirated/tense stops:** besides VOT and burst brightness, the **f0 at the start of the following vowel**
  is compared (aspirated/tense raise it, lenis lowers it), the main cue in Seoul Korean. Hints say so ("start the vowel on a higher pitch").
- Alignment cost is O(frames²) in pure Python: fine for a few seconds of speech; vectorise `compare.dtw` for long passages.

## Reference audio

`ReferenceStore` resolves, in order: recorded whole entry → concatenated recorded tokens → synthesised bootstrap.

| Sounds | Source | Status |
|---|---|---|
| **Vowels i a u ɯ o ʌ** | Ohio State IPA chart, one male speaker, f0 ≈ 100 Hz (`tools/import_ohio_state.py`, CC BY-NC) | **real**; formants plausible (a 786/1289, u 340/892, ɯ 301/1037 Hz) |
| **m n ŋ s h l j ɕ w** | Seeing Speech, one female speaker (`tools/import_seeingspeech.py`) | **real**; reuse terms unstated → **academic, non-commercial use only** (project decision), do not redistribute |
| e, ɛ, all stops (plain/aspirated/tense), affricates, ɾ | built-in formant synthesiser | **still synthetic** |

Why the rest is not imported (each checked by measurement):
- **OSU `e`/`ɛ`:** both buttons link to the *same* clip, which is not a vowel recording.
- **OSU stops/affricates:** the clips are generic IPA `[Cə, əCə]` tokens shared with other languages' charts (the
  documentation says so). Their VOT does not follow the Korean tense/lax/aspirated pattern: the chart's "tense" `k` measures
  163 ms VOT, longer than its "lax" `kʰ` at 88 ms. Note the chart's labels also differ from this project's: its `p`/`pʰ`/`pʰʰ` are
  Korean tense (ㅃ) / lax (ㅂ) / aspirated (ㅍ).
- **Seeing Speech vowels:** phonetician's *cardinal* vowels, not Korean qualities (imported only with `--include-cardinal-vowels`, flagged `"use": false`).
- Seeing Speech has no aspirated/tense stops or `tɕ`; p t k ɾ have no clean isolated token.

Imported audio is `.gitignore`d (re-create it with the scripts). Synthetic vowels use approximate seed formants (`ipa.py`);
the real OSU measurements agree with them to within ~100-250 Hz. Real recordings are always preferred once in `references/manifest.json`.

## Formant and voicing backend

`Config.formant_backend="auto"` uses **Praat (parselmouth)** for formants *and* voicing/f0 when installed; otherwise built-in
LPC + autocorrelation. **Treat Praat as required for real recordings** (the pipeline warns `no_praat` otherwise):
- LPC gives wrong formants on real voices (OSU male `u` F2 = 3062 Hz instead of ~900; Seeing Speech female `a` F1 = 1430 Hz).
- The built-in voicing detector cannot reliably time VOT; with Praat's voicing, synthetic aspirated/plain/tense `k` measure ≈ 100/50/30 ms.
- Synthetic test speakers are the opposite for formants (LPC is exact on all-pole synthesis), so the unit tests pin LPC for formants and use Praat for the VOT test.

Bugs found by testing on real recordings: the voicing detector assumed f0 ≥ 120 Hz and reported 300-400 Hz for a ~100 Hz male voice
(now fixed, 92-107 Hz); speaker-size normalisation from F3 alone was unstable (now blends F3 ratio with f0^0.3).

## Verified behaviour

**Synthetic speakers** (`tests/`, 16 tests; Praat set 16/16, without Praat 15 + 1 skipped): correct vowel ≈ 0.89, wrong vowel ≈ 0.27-0.32 with
the right hint; wrong sound in a sentence flagged on that token only; coda stops tracked, not scored.

**Real speakers** (female Seeing Speech cardinal vowels as "students" vs male OSU references, Praat): `i`, `o`, `a` correctly identified (0.72 / 0.69 / 0.74);
`ɯ`, `u`, `ʌ` are confused with their back-vowel neighbours. This is an imperfect test: cardinal vowels are not Korean vowels (e.g. cardinal 14 is `[ɤ]`).
**Not yet validated on Korean-native or learner speech.** Thresholds (`Config`) are starting points.

## Known limitations

- Uncalibrated until tuned on native + learner recordings; `e`, `ɛ`, stops and affricates still use synthetic references.
- Back-vowel neighbours (`ɯ`/`ʌ`/`u`/`o`) are the hardest contrast; speaker-size normalisation is approximate.
- Tense vs aspirated vs plain stops rely on VOT + burst brightness + vowel-onset f0, all of which need real Korean references to calibrate.
- Nasal place (m/n/ŋ) is judged on spectral shape only. A vowel whose formants cannot be measured is failed with a "speak louder and retry" hint.
- `e`/`ɛ` are merged for most Seoul speakers, so they are interchangeable in practice.

## The tutor's word list and input forms

Google Sheet "KPD Hangul/Korean Words": Level 1 = 14 initial consonants × 10 vowels (140 open syllables); Level 2 = syllables with
final consonants (`rr` column gives the coda: gak, gan, gat, gal, gam, gap, gang); **Level 3 = words, phrases and sentences**. The sheet's
IPA columns are only partly filled, so IPA is **generated from Hangul** by `hangultutor/hangul.py`.

**The tutor may send Hangul, IPA, or a mix** (`"카"`, `"kʰa"`, `"저는 kʰa"`): any target containing Hangul is converted, other
characters pass through. Spaces and punctuation are ignored when scoring.

`hangul.to_ipa` gives the *surface* pronunciation, applying inside a word: final-consonant neutralisation, compound finals
(읽어 → ilkʌ), liaison (also across spaces), palatalisation (같이 → katɕʰi), ㅎ aspiration/deletion (좋다 → tɕotʰa, 좋아 → tɕoa),
nasalisation (국물 → kuŋmul), ㄹ→ㄴ (심리 → ɕimni), lateralisation (신라 → ɕilːa), tensification after obstruent codas
(학교 → hak̚k͈jo), ㅢ variants. 29 examples are unit-tested; all 11,172 syllables convert to known sounds.
**Not modelled:** intervocalic voicing of lenis stops, tensification after ㄴ/ㅁ in verb morphology and Sino-Korean ㄹ words (발달),
ㅅ-insertion, exceptions (의견란), rules *across* a space other than liaison. Have a native speaker spot-check Level 3 items before
relying on them: a wrong expected pronunciation will be taught as right.

## Long utterances (phrases, sentences)

- **Alignment** (`compare.dtw`) is vectorised along anti-diagonals and verified identical to the plain double loop: a 10 s sentence
  aligns in ~0.2 s (was quadratic Python). End-to-end a 3-phrase sentence takes ~3 s (more with Praat).
- **Pauses:** silent gaps ≥ 250 ms inside an utterance are shortened to 100 ms before alignment (reported as `timing.pauses`), so a hesitation
  does not stretch the sounds around it. Stop closures are untouched.
- **VOT** finds the burst as the first sharp rise above the silence floor, so a stop after a pause is measured correctly.
- **Nasals/laterals** must be voiced (a silent closure is not an `ŋ`): a student who reads 국물 as [kukmul] fails on the `ŋ`.
- Alignment hides *deleted* sounds unless another metric catches them (voicing, duration); expect misses for dropped weak sounds.

`python3 tools/coverage.py --level1 --finals` reports what the list needs: 26 distinct sounds, **14 with real recordings**. Still synthetic-only:
`k t p tɕ tɕʰ kʰ tʰ pʰ ɾ` and coda stops `k̚ t̚ p̚`. `--missing references/needed_level1.txt` lists the 90 Level-1 syllables still needing real stops/affricates/ɾ.

## Getting more real recordings (native speakers: Forvo or your own)

1. **Forvo** (official API; Non-Profit/academic plan ≈ 500 requests/day, no commercial use, attribution required):
   `FORVO_KEY=… python3 tools/import_forvo.py references/needed_level1.txt` then `python3 tools/import_recordings.py forvo_clips/clips.csv`.
   Forvo is a *word* dictionary: single syllables like `다` may not exist; real words containing the sounds (e.g. 다리, 카메라) work too, because
   alignment splits a word into its sounds. The importer is written to the documented endpoint but **not run against a live key**.
2. **Your own speakers:** any folder of wav/mp3 + a CSV (`file,text,speaker,source,license`) goes through the same `import_recordings.py`.
3. Each clip is split into per-sound segments by aligning it to the synthetic template (synthetic test: median 10 ms, worst 39 ms centre error;
   real speech will be rougher), and a **Praat TextGrid** is written to `references/textgrids/`. Open it in Praat, correct boundaries, re-run
   the import: corrected TextGrids take precedence. Entries from unreviewed auto-segmentation are marked `"segments_source": "auto"`.
4. Use several speakers (both sexes); at scoring time the closest speaker wins.

## Next data step (not done)

[Zeroth-Korean](https://www.openslr.org/40) (CC BY 4.0, ~115 native speakers, ~10 GB) would give real Korean speech to calibrate thresholds and to cut
real stop/vowel tokens, but needs Hangul→IPA conversion and forced alignment first. YouTube was not used: clips cannot be verified or
cleanly licensed, and labelling phone boundaries needs listening (the TextGrid review step above is where a human listens).

## Hesitation and filler ("hmm... I don't know...")
A learner may press Record and talk before the real attempt (or after it). DTW is anchored at both ends, so scoring the whole
recording would force the filler onto the target's sounds. `pipeline._find_attempt` therefore locates the attempt first:
the item is split at silences (`word_gap_ms`), every contiguous group of chunks whose length is within `attempt_ratio` of the
reference is a candidate, each candidate is scored normally, and the best wins. The whole item is always a candidate and is
kept unless a sub-window beats it by `attempt_margin`, so multi-word items with pauses between words are unchanged.
(Plain subsequence/open-end DTW was tried first and rejected: it matches the whole reference to a ~150 ms sliver of audio.)
With "next" click times, all speech inside an item's window is passed on (it used to keep only the run overlapping the window
most, which could be the filler).

Per word, `timing` now has `onset_ms_abs` = start of the ATTEMPT (so `response_ms` is the time before the attempt, not before the
"hmm"), `first_sound_ms_abs` (first sound of any kind), `leading_speech_ms` and `trailing_speech_ms` (non-attempt speech
around it). If an item has several speech chunks and none scores >= `no_attempt_score` (0.50), the word returns
`no_attempt: true`, score 0, no tokens, and the feedback "I didn't hear an attempt at ...".

Limits: no speech recognition, so a filler that sounds like the target (a nasal "hmm" before ㅁ/ㄴ words) can be absorbed
into the match. `no_attempt_score` and the candidate-length range are uncalibrated (tuned on synthetic hum/"I don't know"
filler only); a single speech chunk is never classed as "no attempt", because a wrong attempt scoring low is
indistinguishable from a hum. Without click times and with several items, a filler chunk still breaks segmentation ("Found N
spoken chunks but expected n"): send click times.

## CTA-driven feedback (`hangultutor/cta.py`)
Feedback follows the cognitive task analysis: learners fail at different layers, so each layer is its own knowledge component
and gets its own response. Every word in the `/analyze` result carries `feedback` (text), `diagnosis` (error log: `kc`, `layer`,
`error_type`, `bug_candidates`, `hint_level`), `drills` and `rule_environments`.

| CTA error type | KC | Detected from | Tutor response |
|---|---|---|---|
| English anchor mismatch (ㅊ as "J", ㅍ as "M") | letters | failed consonant with a look-alike partner (ㅊ/ㅈ, ㅍ/ㅁ, ㅌ/ㄷ, ㅂ/ㅁ) | `contrast` drill (차 vs 자) + audio, plus the stop-contrast hint |
| Missed / over-applied rule | R1, R2, R3 | failed (or, for R1, marginal-formant) first sound of the syllable after a rule junction | attempt 1: cue without naming the rule ("look at the sound before ㄹ"); attempt >= 2: the explanation with the respelling (편리 → 펼리); `contrast` drill 연락 vs 종로 (R1 vs R2 interleaved) |
| Vowel / ㄹ substitution | vowels, R7 | `sounds_like` != target vowel; failed ㄹ tap | mouth-position cue + `contrast` drill (어 vs 아); "flap, not the English r" |
| Vowel combinations | vowel_combos | failed glide/vowel in 워/와, 원/완 , ㅕ/ㅑ, ㅠ/ㅛ | `contrast` drill (워 vs 와) + cue for the vowel after the glide |
| No re-chunking | rechunk | word >= 1.4x the reference length or a pause inside a multi-syllable word | `reread` drill: say it again as one word, with the reference duration as the time to beat |

The tutor sends `hint_level` (attempt number, int or one per item) in `/analyze`; a word with a rule or combination error no longer
passes. R1 failures list both `missed_rule` and `over_applied_R2` in `bug_candidates`: the audio cannot separate them, and the
hint (look at the sound before ㄹ, then the deciding step) is the same for both.

**Limitation: rule errors the audio cannot hear.** Nasal formants are skipped on purpose and token length comes from the DTW
alignment, so a tap/[l] said where the target is [n] (심리 → "심리", R2) passes. Each entry of `rule_environments` has
`verifiable: false` for these (R2, and R3 when the moved onset is a nasal/tap): the tutor should show the cue BEFORE the
attempt for them rather than wait for an error it cannot detect. Not built: the placement diagnostic and error-log-driven word
selection (the `diagnosis` list is the input for that); thresholds are uncalibrated on learner speech.

## CTAT integration (`ctat/`)
`ctat/hangul_recorder.js` + `ctat/demo.html`: Start recording / Next word buttons, one upload per batch, feedback shown only at
the end of the batch. Student metrics per word (`summary[]` in the response): `response_ms` (time from Start or the previous
Next until speech begins; unknown for items after the first when no click times are sent) and `accuracy` (0-1 score).
Each word is reported to the behavior graph as `pass` / `skip` / `fail:<category>` (hard fail, no partial credit).
`wordN_response_ms`, `wordN_accuracy` and `wordN_junction` are **not** graded: they have no edges in the graph, so
`CTAT_LOG` sends them with `processComponentAction(sai, DO_NOT_TUTOR, true)`, which logs an `ATTEMPT` for DataShop
without reaching the tracer. Both calls are verified against a live tutor (CTAT current, on TutorShop): outcomes trace
and move the skill bars, telemetry leaves them untouched. Re-check on a CTAT upgrade.
Mock mode: `ctat/demo.html` ships with "Mock mode" ticked (`config: {mock: true}`): no microphone or server, canned
`/analyze`-shaped results (odd items pass, even items fail) so the CTAT wiring and behavior graph can be tested alone.
