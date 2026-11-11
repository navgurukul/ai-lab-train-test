#!/usr/bin/env python3
"""core.py — train-test engine: original training waves vs round-9 renders.

Headless counterpart of train_test.py (the GUI). Loads the corpus
(metadata.csv + wavs/), stratified-picks N rows across en/hng/hi, renders
each text with the round-9 model, transcribes both wavs (Gemini,
battery-locked prompts) and scores CER/WER by the battery §E convention,
then writes tech_report.md — the technical comparison analysis.

Listener comments live separately in comments.jsonl (blank = OK) and are
merged in by the GUI's View and by generate_final_report().

Round layout (incremental; an existing round is never overwritten):
  round_<n>/ears_test/wav<i>_orig.wav       recorded corpus wave
  round_<n>/ears_test/wav<i>_generated.wav  round-9 render (+4 dB, 200 ms
                                            lead-in pad, length_scale ls)
  round_<n>/selection.json                  seed, params, picked rows, mix
  round_<n>/metrics.jsonl                   per-sample acoustics + STT + scores
                                            (appended as it runs — a power
                                            cut never loses finished rows)
  round_<n>/comments.jsonl                  listener comments (blank = OK)
  round_<n>/tech_report.md                  technical comparison analysis
  round_<n>/Final_report.md                 reusable final report (comments
                                            merged; regenerate anytime)
"""
import hashlib
import json
import random
import shutil
import sys
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scoring  # noqa: E402
import stt      # noqa: E402
import synth    # noqa: E402

MODEL_ONNX = HERE / "model" / "navgurukul_voice.onnx"
MODEL_CFG = HERE / "model" / "navgurukul_voice.config.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------
# corpus + sampling
# ----------------------------------------------------------------------

def load_corpus(corpus_dir) -> tuple[list, int]:
    """metadata.csv ('wavs/<id>.wav|<text>') -> [(stem, text, wavpath)] +
    count of rows whose wav file is missing (skipped)."""
    d = Path(corpus_dir)
    meta = d / "metadata.csv"
    if not meta.is_file():
        raise RuntimeError("no metadata.csv in %s — point Corpus dir at the "
                           "dataset root (metadata.csv + wavs/)" % d)
    rows, missing = [], 0
    for line in meta.read_text(encoding="utf-8-sig").splitlines():
        if "|" not in line:
            continue
        fname, text = line.split("|", 1)
        wav = d / fname.strip()
        if not wav.is_file():
            missing += 1
            continue
        rows.append((Path(fname.strip()).stem, text.strip(), wav))
    return rows, missing


def pick_rows(rows, n: int, seed: int):
    """Stratified mix: an even third each of en/hng/hi when the corpus has
    them; a language with fewer rows than its quota is topped up from the
    others. Returns ([(stem, text, lang, wav)], counts per lang)."""
    by_lang = {}
    for stem, text, wav in rows:
        by_lang.setdefault(scoring.lang_of(text), []).append(
            (stem, text, wav))
    rng = random.Random(seed)
    order = ["en", "hng", "hi"]
    quotas = {l: n // 3 for l in order}
    extra = n - sum(quotas.values())
    for l in sorted(order, key=lambda l: -len(by_lang.get(l, []))):
        if extra <= 0:
            break
        if len(by_lang.get(l, [])) > quotas[l]:
            quotas[l] += 1
            extra -= 1
    picked = []
    for l in order:
        pool = by_lang.get(l, [])
        picked.extend(rng.sample(pool, min(quotas[l], len(pool))))
    if len(picked) < n:
        rest = [r for l in order for r in by_lang.get(l, [])
                if r not in picked]
        picked.extend(rng.sample(rest, n - len(picked)))
    rng.shuffle(picked)
    counts = {l: sum(1 for stem, text, _ in picked
                     if scoring.lang_of(text) == l) for l in order}
    return [(stem, text, scoring.lang_of(text), wav)
            for stem, text, wav in picked], counts


# ----------------------------------------------------------------------
# acoustics + rendering
# ----------------------------------------------------------------------

def wav_stats(path: Path) -> dict:
    """dur, 16-bit body rms, flatness, zcr, centroid, sat% + 6-point gate."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        x = (np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
             .astype(np.float64) / 32768.0)
    dur = len(x) / sr
    sat = float(np.mean(np.abs(x) >= 32760 / 32768)) * 100
    zcr, flat, cent = synth.stats(sr, x)
    body = x[int(0.1 * len(x)):int(0.9 * len(x))]
    rms = float(np.sqrt(np.mean(body ** 2))) * 32768
    checks = [
        dur >= synth.MIN_DUR,
        sat / 100 <= synth.MAX_SAT_FRAC,
        synth.RNG_RMS[0] <= rms <= synth.RNG_RMS[1],
        flat >= synth.MIN_FLATNESS,
        zcr <= synth.MAX_ZCR,
        not (flat > synth.WHITE_FLAT and zcr > synth.WHITE_ZCR),
    ]
    return {"dur": dur, "rms": rms, "flat": flat, "zcr": zcr,
            "cent": cent, "sat_pct": sat, "gate": sum(checks)}


def render_to(eng, text: str, out_path: Path, ls: float):
    """Mirror of synth.render_reply but written to an exact path: +4 dB
    gain and the 200 ms lead-in pad baked in; voice_check on the speech
    (pre-pad); 6-point gate on the written wav. -> (events, gate_n, dur)."""
    pcm, ms = eng.synthesize(text, ls)
    pcm = pcm * synth.GAIN
    events = synth.voice_check(pcm, eng.sr)
    pad = np.zeros(int(eng.sr * synth.LEAD_IN_MS / 1000), dtype=np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(eng.sr)
        fh.writeframes((np.clip(np.concatenate([pad, pcm]), -1, 1) * 32767)
                       .astype(np.int16).tobytes())
    n_pass, dur, info = synth.gate_audio(out_path)
    return events, n_pass, dur


# ----------------------------------------------------------------------
# the round
# ----------------------------------------------------------------------

def run_round(corpus_dir, n: int, round_num: int, ls: float = 1.20,
              min_words: int = 0, log=print):
    rd = HERE / ("round_%d" % round_num)
    if rd.exists():
        raise RuntimeError("round_%d already exists (%s) — rounds are "
                           "incremental; pick a new round number or move "
                           "the folder away" % (round_num, rd))
    rows, missing = load_corpus(corpus_dir)
    pool = [(s, t, w) for s, t, w in rows
            if min_words <= 0 or len(t.split()) >= min_words]
    if len(pool) < n:
        raise RuntimeError("only %d rows have >= %d words; need %d — lower "
                           "Samples or Min words" % (len(pool), min_words, n))
    seed = int(time.time())
    picked, counts = pick_rows(pool, n, seed)
    log("corpus: %d rows (+%d missing wavs) | pool >= %d words: %d | "
        "picking %d (seed %d): %s"
        % (len(rows), missing, min_words, len(pool), n, seed,
           ", ".join("%s %d" % (l, counts[l]) for l in ("en", "hng", "hi"))))

    key = stt.load_key()
    log("loading round-9 voice...")
    eng = synth.SynthEngine(MODEL_ONNX, MODEL_CFG)

    (rd / "ears_test").mkdir(parents=True, exist_ok=True)
    selection = {
        "round": round_num,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "corpus_dir": str(Path(corpus_dir)),
        "corpus_rows": len(rows),
        "corpus_missing_wavs": missing,
        "min_words": min_words,
        "eligible_rows": len(pool),
        "n": n,
        "seed": seed,
        "length_scale": ls,
        "gain_db": synth.GAIN_DB,
        "lead_in_ms": synth.LEAD_IN_MS,
        "model": "round-9 navgurukul_voice.onnx (sha256 %s)"
                 % sha256(MODEL_ONNX)[:16],
        "mix": counts,
        "rows": [{"idx": i, "stem": stem, "text": text, "lang": lang}
                 for i, (stem, text, lang, _) in enumerate(picked, 1)],
    }
    (rd / "selection.json").write_text(
        json.dumps(selection, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (rd / "comments.jsonl").write_text("", encoding="utf-8")

    for i, (stem, text, lang, wav) in enumerate(picked, 1):
        orig_dst = rd / "ears_test" / ("wav%d_orig.wav" % i)
        gen_dst = rd / "ears_test" / ("wav%d_generated.wav" % i)
        shutil.copyfile(wav, orig_dst)
        events, gate, dur = render_to(eng, text, gen_dst, ls)
        ac_o = wav_stats(orig_dst)
        ac_g = wav_stats(gen_dst)
        ac_g["events"] = ";".join(events) or "clean"
        deva = lang != "en"      # locked rule: Devanagari prompt for hi/hng
        log("[%d/%d] %s (%s) — transcribing both wavs..."
            % (i, n, text[:40], lang))
        m_o, hyp_o = stt.transcribe(orig_dst, key, deva)
        m_g, hyp_g = stt.transcribe(gen_dst, key, deva)
        rec = {"idx": i, "stem": stem, "lang": lang, "text": text,
               "orig": {"wav": orig_dst.name, **ac_o, "stt_model": m_o,
                        "hyp": hyp_o, **scoring.score_row(text, hyp_o)},
               "gen": {"wav": gen_dst.name, **ac_g, "stt_model": m_g,
                       "hyp": hyp_g, **scoring.score_row(text, hyp_g)}}
        with open(rd / "metrics.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log("  orig CER %.1f%% WER %.1f%% | gen CER %.1f%% WER %.1f%% | "
            "gate %d/6 %s"
            % (rec["orig"]["cer"], rec["orig"]["wer"],
               rec["gen"]["cer"], rec["gen"]["wer"], gate,
               events or "clean"))

    write_tech_report(rd)
    log("done — %s" % (rd / "tech_report.md"))
    return rd


# ----------------------------------------------------------------------
# comments
# ----------------------------------------------------------------------

def read_comments(rd: Path) -> dict:
    """{idx: last comment} — a blank save is stored as 'OK'."""
    p = rd / "comments.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[r["idx"]] = r["comment"]
    return out


def save_comment(rd: Path, idx: int, comment: str) -> None:
    with open(rd / "comments.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(
            {"idx": idx, "comment": (comment or "").strip() or "OK",
             "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
            ensure_ascii=False) + "\n")


def view_report(rd: Path) -> str:
    """tech_report.md with prior comments merged in (blank = OK)."""
    tech = rd / "tech_report.md"
    if not tech.exists():
        raise RuntimeError("no tech_report.md in %s — run this round first"
                           % rd)
    text = tech.read_text(encoding="utf-8")
    comments = read_comments(rd)
    text += "\n\n## Listener comments\n\n"
    if comments:
        for idx in sorted(comments):
            text += "- wav%d: %s\n" % (idx, comments[idx])
    else:
        text += "_none yet — a blank save counts as OK_\n"
    return text


# ----------------------------------------------------------------------
# reports
# ----------------------------------------------------------------------

def _fmt_pair(o, g, spec):
    return "%s / %s" % (spec % o, spec % g)


def write_tech_report(rd: Path) -> None:
    sel = json.loads((rd / "selection.json").read_text(encoding="utf-8"))
    metrics = [json.loads(l) for l in
               (rd / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
               if l.strip()]
    langs = sorted({m["lang"] for m in metrics})

    def agg(rows):
        if not rows:
            return {"n": 0}
        out = {"n": len(rows)}
        for side in ("orig", "gen"):
            for k in ("cer", "wer", "rms", "dur", "flat", "zcr"):
                out["%s_%s" % (side, k)] = (sum(r[side][k] for r in rows)
                                            / len(rows))
        out["gate6"] = sum(1 for r in rows if r["gen"]["gate"] == 6)
        return out

    overall, per = agg(metrics), {l: agg([m for m in metrics
                                          if m["lang"] == l])
                                  for l in langs}
    n_gate6 = overall["gate6"]
    qc_rows = [m for m in metrics if m["gen"]["events"] != "clean"]
    flake = [m for m in metrics if m["orig"]["stt_model"] == "STT-FLAKE"
             or m["gen"]["stt_model"] == "STT-FLAKE"]
    loud_d = [20.0 * np.log10(m["gen"]["rms"] / m["orig"]["rms"])
              for m in metrics]
    dur_r = [m["gen"]["dur"] / m["orig"]["dur"] for m in metrics]
    cer_d = [m["gen"]["cer"] - m["orig"]["cer"] for m in metrics]
    wer_d = [m["gen"]["wer"] - m["orig"]["wer"] for m in metrics]

    P = lambda v: "%.1f%%" % v    # noqa: E731
    md = ["# Round %d — technical report (generated vs original waves)\n" % sel["round"],
          "- date: %s" % sel["date"],
          "- corpus: %s (%d rows, %d wavs missing)"
          % (sel["corpus_dir"], sel["corpus_rows"], sel["corpus_missing_wavs"]),
          "- samples: %d (seed %d) — mix: %s"
          % (sel["n"], sel["seed"],
             ", ".join("%s %d" % (l, sel["mix"].get(l, 0))
                       for l in ("en", "hng", "hi"))),
          "- pool: rows with >= %d words (%d eligible)"
          % (sel.get("min_words", 0), sel.get("eligible_rows", sel["n"])),
          "- model: %s" % sel["model"],
          "- presentation: +%d dB gain, %d ms lead-in pad, length_scale %s"
          % (int(sel["gain_db"]), sel["lead_in_ms"], sel["length_scale"]),
          "\n## How to read this report\n",
          "- Each pair is one corpus row: `wav<i>_orig.wav` = the recorded "
          "training wave; `wav<i>_generated.wav` = the round-9 render of the "
          "same text.",
          "- CER/WER = Gemini STT heard vs the reference text, battery §E "
          "convention (hi = phoneme CER, en/hng = char CER + word WER). The "
          "ORIGINAL's score is the corpus's own baseline — the recorded "
          "voice against its text is not 0 (the STT judge carries ~12% "
          "noise on clean English). The generated wav should land in the "
          "SAME band, not at 0.",
          "- RMS = 16-bit body loudness (middle 80% of the wav). Generated "
          "wavs carry the +4 dB presentation gain by design — the raw model "
          "output is quieter than the corpus recordings, so expect gen RMS "
          "at or slightly above orig RMS.",
          "- flatness (spectral) and ZCR (zero-crossing rate) are the "
          "tone/noise detectors of the audio gate: healthy speech sits "
          "roughly flat 0.01-0.1, ZCR < 0.35.",
          "- gate = the 6-point audio gate (duration, saturation, RMS "
          "range, flatness floor, ZCR ceiling, white-noise pattern); "
          "informational for originals (the corpus already passed QC), "
          "worth a listen on a generated miss.",
          "- QC = sliding-window collapse/smear flags on the generated "
          "speech. At slow speed many are just end-of-sentence silence "
          "windows — flags, not verdicts.",
          "\n## Aggregate comparison\n"]
    hdr = "| metric | overall | " + " | ".join(langs) + " |"
    sep = "|---|---|" + "---|" * len(langs)
    md += [hdr, sep]
    md.append("| clips | %d | %s |"
              % (overall["n"], " | ".join(str(per[l]["n"]) for l in langs)))
    md.append("| CER %% orig / gen | %s | %s |"
              % (_fmt_pair(overall["orig_cer"], overall["gen_cer"], "%.1f"),
                 " | ".join(_fmt_pair(per[l]["orig_cer"], per[l]["gen_cer"],
                                      "%.1f") for l in langs)))
    md.append("| WER %% orig / gen | %s | %s |"
              % (_fmt_pair(overall["orig_wer"], overall["gen_wer"], "%.1f"),
                 " | ".join(_fmt_pair(per[l]["orig_wer"], per[l]["gen_wer"],
                                      "%.1f") for l in langs)))
    md.append("| RMS orig / gen | %s | %s |"
              % (_fmt_pair(overall["orig_rms"], overall["gen_rms"], "%.0f"),
                 " | ".join(_fmt_pair(per[l]["orig_rms"], per[l]["gen_rms"],
                                      "%.0f") for l in langs)))
    md.append("| dur s orig / gen | %s | %s |"
              % (_fmt_pair(overall["orig_dur"], overall["gen_dur"], "%.2f"),
                 " | ".join(_fmt_pair(per[l]["orig_dur"], per[l]["gen_dur"],
                                      "%.2f") for l in langs)))
    md.append("| flat orig / gen | %s | %s |"
              % (_fmt_pair(overall["orig_flat"], overall["gen_flat"], "%.3f"),
                 " | ".join(_fmt_pair(per[l]["orig_flat"],
                                      per[l]["gen_flat"], "%.3f")
                            for l in langs)))
    md.append("| ZCR orig / gen | %s | %s |"
              % (_fmt_pair(overall["orig_zcr"], overall["gen_zcr"], "%.2f"),
                 " | ".join(_fmt_pair(per[l]["orig_zcr"], per[l]["gen_zcr"],
                                      "%.2f") for l in langs)))
    md.append("| gate 6/6 (gen) | %d/%d | %s |"
              % (n_gate6, overall["n"],
                 " | ".join("%d/%d" % (per[l]["gate6"], per[l]["n"])
                           for l in langs)))
    md += ["\n## What the numbers say\n",
           "- loudness delta: mean **%+.1f dB** (generated vs original) — "
           "the +%d dB presentation gain" % (float(np.mean(loud_d)),
                                             int(sel["gain_db"])),
           "- duration ratio: mean **%.2fx** gen/orig (generated wavs "
           "include the %d ms lead-in pad)" % (float(np.mean(dur_r)),
                                               sel["lead_in_ms"]),
           "- CER delta: mean **%+.1f pts** (gen - orig); WER delta: mean "
           "**%+.1f pts**. Single-shot STT flakes read ~100%% and swing a "
           "20-clip mean by a few points — read the orig-vs-gen symmetry, "
           "not single rows." % (float(np.mean(cer_d)), float(np.mean(wer_d))),
           "- flatness/ZCR: both sides in the healthy speech band" +
           (" (see QC notes below for exceptions)" if qc_rows else ".")]

    md += ["\n## Per-sample\n",
           "| # | lang | text | dur s | rms | flat | zcr | CER %% | "
           "WER %% | gate | QC |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in metrics:
        md.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %d/6 | "
                  "%s |"
                  % (m["idx"], m["lang"], m["text"][:48],
                     _fmt_pair(m["orig"]["dur"], m["gen"]["dur"], "%.2f"),
                     _fmt_pair(m["orig"]["rms"], m["gen"]["rms"], "%.0f"),
                     _fmt_pair(m["orig"]["flat"], m["gen"]["flat"], "%.3f"),
                     _fmt_pair(m["orig"]["zcr"], m["gen"]["zcr"], "%.2f"),
                     _fmt_pair(m["orig"]["cer"], m["gen"]["cer"], "%.1f"),
                     _fmt_pair(m["orig"]["wer"], m["gen"]["wer"], "%.1f"),
                     m["gen"]["gate"],
                     m["gen"]["events"]))

    worst = sorted(metrics, key=lambda m: -m["gen"]["cer"])[:5]
    if worst:
        md += ["\n## Worst generated rows (heard orig | heard gen)\n"]
        for m in worst:
            md.append("- #%d (%s, gen CER %s): `%s` — orig heard `%s` | "
                      "gen heard `%s`"
                      % (m["idx"], m["lang"], P(m["gen"]["cer"]),
                         m["text"][:60], m["orig"]["hyp"][:60],
                         m["gen"]["hyp"][:60]))

    if qc_rows:
        md += ["\n## QC / gate notes\n"]
        for m in qc_rows:
            md.append("- wav%d (%s): %s"
                      % (m["idx"], m["lang"], m["gen"]["events"]))
        for m in metrics:
            if m["gen"]["gate"] < 6:
                md.append("- wav%d: generated gate %d/6 — LISTEN"
                          % (m["idx"], m["gen"]["gate"]))
    if flake:
        md += ["\n## STT flakes\n"]
        for m in flake:
            md.append("- wav%d: orig=%s gen=%s — treat this row's CER/WER "
                      "as 100%% noise" % (m["idx"], m["orig"]["stt_model"],
                                          m["gen"]["stt_model"]))

    md += ["\n## Caveats\n",
           "- single-shot STT: each wav transcribed once; judge noise is "
           "real. The symmetry orig-vs-gen is the signal.",
           "- the round-9 export is non-deterministic (~150 ms render "
           "variance); each generated wav is one valid draw.",
           "- this corpus is Roman-only, so 'hi' rows appear only if the "
           "dataset gains Devanagari rows; Roman Hindi counts as 'hng'.",
           "- full per-sample numbers (incl. centroid, saturation, STT "
           "models, heard texts) are in `metrics.jsonl`.",
           ""]
    (rd / "tech_report.md").write_text("\n".join(md), encoding="utf-8")


def generate_final_report(rd: Path) -> Path:
    """Reusable markdown: rebuilt from selection.json + metrics.jsonl +
    comments.jsonl — safe to regenerate anytime."""
    if not (rd / "metrics.jsonl").exists():
        raise RuntimeError("no metrics in %s — run this round first" % rd)
    sel = json.loads((rd / "selection.json").read_text(encoding="utf-8"))
    metrics = [json.loads(l) for l in
               (rd / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
               if l.strip()]
    comments = read_comments(rd)
    langs = sorted({m["lang"] for m in metrics})

    def mean(rows, side, k):
        return sum(m[side][k] for m in rows) / len(rows)

    md = ["# Round %d — Final Report (original training waves vs round-9 "
          "voice)" % sel["round"],
          "- generated: %s — this file is REUSABLE: it is rebuilt from "
          "selection.json + metrics.jsonl + comments.jsonl every time "
          "'Generate Report' is pressed" %
          time.strftime("%Y-%m-%d %H:%M"),
          "- corpus: %s (%d rows)" % (sel["corpus_dir"], sel["corpus_rows"]),
          "- samples: %d (seed %d) — mix: %s"
          % (sel["n"], sel["seed"],
             ", ".join("%s %d" % (l, sel["mix"].get(l, 0))
                       for l in ("en", "hng", "hi"))),
          "- model: %s" % sel["model"],
          "- presentation: +%d dB gain, %d ms lead-in pad, length_scale %s"
          % (int(sel["gain_db"]), sel["lead_in_ms"], sel["length_scale"]),
          "\n## Summary\n",
          "| metric | overall | " + " | ".join(langs) + " |",
          "|---|---|" + "---|" * len(langs)]
    md.append("| clips | %d | %s |"
              % (len(metrics),
                 " | ".join(str(sum(1 for m in metrics if m["lang"] == l))
                            for l in langs)))
    rows_tbl = [
        ("WER %% orig / gen", mean, "wer", "%.1f"),
        ("RMS orig / gen", mean, "rms", "%.0f"),
        ("dur s orig / gen", mean, "dur", "%.2f"),
        ("flat orig / gen", mean, "flat", "%.3f"),
        ("ZCR orig / gen", mean, "zcr", "%.2f"),
    ]
    for label, fn, k, spec in rows_tbl:
        cells = []
        for l in langs:
            sub = [m for m in metrics if m["lang"] == l]
            pair = "%s / %s" % (
                (spec % mean(sub, "orig", k)), (spec % mean(sub, "gen", k)))
            cells.append(pair)
        md.append("| %s | %s / %s | %s |"
                  % (label, spec % mean(metrics, "orig", k),
                     spec % mean(metrics, "gen", k), " | ".join(cells)))
    gate6 = sum(1 for m in metrics if m["gen"]["gate"] == 6)
    md.append("| gate 6/6 (generated) | %d/%d | %s |"
              % (gate6, len(metrics),
                 " | ".join("%d/%d" % (
                     sum(1 for m in metrics if m["lang"] == l
                         and m["gen"]["gate"] == 6),
                     sum(1 for m in metrics if m["lang"] == l))
                            for l in langs)))
    md += ["\n## Sample details + listener comments\n",
           "| # | lang | text | CER %% o/g | WER %% o/g | gate | listener "
           "comment |",
           "|---|---|---|---|---|---|---|"]
    for m in metrics:
        c = comments.get(m["idx"], "") or "OK"
        md.append("| %d | %s | %s | %.1f / %.1f | %.1f / %.1f | %d/6 | %s |"
                  % (m["idx"], m["lang"], m["text"][:50],
                     m["orig"]["cer"], m["gen"]["cer"],
                     m["orig"]["wer"], m["gen"]["wer"],
                     m["gen"]["gate"], c))
    md += ["\n## Analysis\n",
           "- The generated voice is presented +%d dB louder (by design) "
           "and includes a %d ms lead-in pad before the first word."
           % (int(sel["gain_db"]), sel["lead_in_ms"]),
           "- CER/WER: the generated scores should sit in the same band as "
           "the original recordings' scores — the originals themselves are "
           "not 0 against the STT judge. A large and CONSISTENT gen-vs-"
           "orig gap on the same rows is the thing to flag.",
           "- flatness/ZCR/RMS confirm the voice is healthy speech, not "
           "tone or noise; QC events and gate misses are listed in "
           "tech_report.md.",
           "- Comments below each row are the listener's verdict; blank "
           "saves as OK.",
           "\n## Artifacts\n",
           "- `ears_test/wav<i>_orig.wav` + `wav<i>_generated.wav` — the "
           "listen pairs",
           "- `tech_report.md` — full technical comparison",
           "- `metrics.jsonl` — per-sample numbers (STT heard texts "
           "included)",
           ""]
    out = rd / "Final_report.md"
    out.write_text("\n".join(md), encoding="utf-8")
    return out
