# Arzoo train-test — original training waves vs the round-9 voice

A small desktop app that compares the voice's ORIGINAL training
recordings against what the round-9 model generates for the same text.
Each run picks N random corpus rows (even mix of English, Hindi,
Hinglish), renders them with the round-9 model, measures both wavs
acoustically, transcribes both with Gemini STT, scores CER/WER, and
writes a technical report. You listen to the pairs, add a comment per
sample (blank = OK), and generate the final report.

## Setup (once)

1. Python 3.9+ on Windows.
2. Install three packages:
   `pip install onnxruntime numpy g2p_en`
3. `.env` already carries the STT key (Gemini — the only judge trusted
   on this voice). To use your own key, copy `.env.example` to `.env`
   and fill `GEMINI_API_KEY=`.
4. The **dataset**: this folder does NOT include the corpus. Point
   `Corpus dir` at your extracted `TTS_corpus_arzoo_14327` root — the
   folder that contains `metadata.csv` and `wavs/`. (The app's default
   looks one level up, next to the app folder.)

## Run

Double-click `run.bat` (or `python train_test.py`).

## Workflow

1. **Corpus dir** — dataset root (`metadata.csv` + `wavs/`). Browse if
   needed.
2. **Samples** — how many pairs to draw, e.g. `20`.
3. **Round #** — the test run number, e.g. `1`. Rounds are
   incremental: everything lands in `round_<n>/` next to the app, and
   an existing round is never overwritten.
4. **Speed** — speaking rate of the generated wavs (1.0 fast … 1.3
   slow; the tested sweet spot is 1.10–1.25, default 1.20).
5. **Min words** — keep only corpus rows with at least this many words
   (0 = any). For long-wave rounds use ~12: the r9 long-utterance
   passages (25–60 words) live there.
6. **Start Round** — the app randomly picks N corpus wavs (even mix of
   en/hng/hi), renders each text with the round-9 model (+4 dB gain and
   a 200 ms lead-in pad — the standard presentation), transcribes both
   wavs, and writes `round_<n>/tech_report.md`. Takes a few minutes
   (two STT calls per sample).
6. **Listen** — `Play Orig` / `Play Gen` per pair, type a comment per
   sample (blank = OK), **Save Comments**.
7. **View Tech Report** — anytime: the technical comparison (CER, WER,
   RMS, flatness, ZCR, durations, gates, QC) with prior comments
   merged, for the Round # in the box.
8. **Generate Report** — writes `round_<n>/Final_report.md`, a reusable
   markdown rebuilt from the round's data + comments; regenerate
   anytime (e.g. after more comments).

## What lands in round_<n>/

```
round_<n>/ears_test/wav1_orig.wav       recorded corpus wave
round_<n>/ears_test/wav1_generated.wav  round-9 render of the same text
round_<n>/selection.json                seed, params, picked rows, mix
round_<n>/metrics.jsonl                 per-sample acoustics + STT + scores
round_<n>/comments.jsonl                listener comments (blank = OK)
round_<n>/tech_report.md                technical comparison analysis
round_<n>/Final_report.md               reusable final report
```

## Reading the numbers

- **CER/WER** = Gemini STT heard vs the reference text. The ORIGINAL
  wav's score is the corpus's own baseline — the recorded voice against
  its text is not 0 (the STT judge carries ~12% noise on clean
  English). The generated wav should land in the SAME band.
- **RMS** = loudness of the wav body. Generated wavs carry the +4 dB
  presentation gain by design — the raw model output is quieter than
  the corpus recordings, so expect gen at or slightly above orig.
- **flatness / ZCR** = tone and noise detectors. Healthy speech sits
  roughly flat 0.01–0.1 and ZCR < 0.35.
- **gate** = 6-point audio gate (duration, saturation, RMS range,
  flatness floor, ZCR ceiling, white-noise pattern). A miss on a
  generated wav is worth a listen.
- **QC events** = sliding-window collapse/smear flags. At slow speed
  many are just end-of-sentence silence windows — flags, not verdicts.

## Caveats

- Single-shot STT: each wav is transcribed once; a flake reads ~100%.
  Read the orig-vs-gen symmetry, not single rows.
- The round-9 export is non-deterministic (~150 ms render variance);
  each generated wav is one valid draw.
- The corpus is Roman-script: "Hindi" rows are Roman Hindi (Hinglish,
  `hng`). `hi` rows appear only if the dataset gains Devanagari rows.

## Headless (optional)

```
python train_test.py --cli --corpus <dataset root> --n 20 --round 0
```
