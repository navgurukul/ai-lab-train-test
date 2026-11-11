#!/usr/bin/env python3
"""train_test.py — GUI: original training waves vs the round-9 voice.

Workflow:
  1. Corpus dir = the dataset root (metadata.csv + wavs/; default points
     at the sibling TTS_corpus_arzoo_14327 when it exists).
  2. Enter Samples (say 20) and Round # (say 1) — rounds are
     incremental, an existing round_<n> is never overwritten.
  3. Start Round: the app randomly picks N corpus waves (even mix of
     English / Hindi / Hinglish), renders the same texts with the round-9
     model, transcribes both wavs (Gemini) and writes the technical
     report round_<n>/tech_report.md.
  4. Listen: Play Orig / Play Gen per pair, type a comment per sample
     (blank = OK), Save Comments.
  5. View Tech Report anytime (report + prior comments, for the round #
     in the box). Generate Report writes round_<n>/Final_report.md — a
     reusable markdown rebuilt from the round's data + comments.

Headless: `python train_test.py --cli --corpus <dir> --n 20 --round 0`
GUI smoke: `python train_test.py --smoke`
"""
import argparse
import json
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

import winsound

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402

DEFAULT_CORPUS = HERE.parent / "TTS_corpus_arzoo_14327"


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Arzoo train-test — original training waves vs "
                   "round-9 voice")
        root.geometry("980x680")
        self.q = queue.Queue()
        self.worker = None
        self.round_dir = None
        self.ear_frame = None
        self.ear_rows = []

        frm = ttk.LabelFrame(root, text="Round setup", padding=8)
        frm.pack(fill="x", padx=8, pady=6)
        ttk.Label(frm, text="Corpus dir").grid(row=0, column=0, sticky="w")
        self.corpus_var = tk.StringVar(
            value=str(DEFAULT_CORPUS) if DEFAULT_CORPUS.is_dir() else "")
        ttk.Entry(frm, textvariable=self.corpus_var, width=64).grid(
            row=0, column=1, columnspan=4, sticky="we", padx=4)
        ttk.Button(frm, text="Browse...", command=self._browse).grid(
            row=0, column=5, padx=4)
        ttk.Label(frm, text="Samples").grid(row=1, column=0, sticky="w",
                                            pady=4)
        self.n_var = tk.StringVar(value="20")
        ttk.Entry(frm, textvariable=self.n_var, width=8).grid(
            row=1, column=1, sticky="w")
        ttk.Label(frm, text="Round #").grid(row=1, column=2, sticky="e")
        self.round_var = tk.StringVar(value="1")
        ttk.Entry(frm, textvariable=self.round_var, width=8).grid(
            row=1, column=3, sticky="w")
        ttk.Label(frm, text="Speed 1.0 … 1.3").grid(
            row=1, column=4, sticky="e")
        self.speed_var = tk.StringVar(value="1.20")
        ttk.Entry(frm, textvariable=self.speed_var, width=6).grid(
            row=1, column=5, sticky="w")
        ttk.Label(frm, text="Min words (0=any)").grid(
            row=1, column=6, sticky="e")
        self.minw_var = tk.StringVar(value="0")
        ttk.Entry(frm, textvariable=self.minw_var, width=6).grid(
            row=1, column=7, sticky="w")
        self.start_btn = ttk.Button(frm, text="Start Round",
                                    command=self._start)
        self.start_btn.grid(row=1, column=8, padx=8)

        act = ttk.Frame(root, padding=4)
        act.pack(fill="x", padx=8)
        ttk.Button(act, text="View Tech Report",
                   command=self._view_report).pack(side="left", padx=4)
        ttk.Button(act, text="Generate Report",
                   command=self._generate_report).pack(side="left", padx=4)
        ttk.Button(act, text="Open Round Folder",
                   command=self._open_round).pack(side="left", padx=4)
        self.status_var = tk.StringVar(value="Idle — fill the fields and "
                                              "Start Round.")
        ttk.Label(act, textvariable=self.status_var).pack(
            side="left", padx=12)

        self.log = scrolledtext.ScrolledText(root, height=7, wrap="word",
                                             font=("Consolas", 9))
        self.log.pack(fill="x", padx=8, pady=4)
        self.log.insert("1.0", "Log:\n")
        self.log.config(state="disabled")

    # ---- actions ----
    def _browse(self):
        chosen = filedialog.askdirectory(title="Dataset root "
                                               "(metadata.csv + wavs/)")
        if chosen:
            self.corpus_var.set(chosen)

    def _start(self):
        try:
            corpus = Path(self.corpus_var.get().strip() or ".")
            n = int(self.n_var.get())
            round_num = int(self.round_var.get())
            ls = float(self.speed_var.get())
            min_words = int(self.minw_var.get())
        except ValueError:
            messagebox.showerror("Input", "Samples, Round # and Min words "
                                          "must be whole numbers; Speed a "
                                          "number like 1.20")
            return
        if not (corpus / "metadata.csv").is_file():
            messagebox.showerror("Corpus", "No metadata.csv in %s — point "
                                           "Corpus dir at the dataset root"
                                 % corpus)
            return
        if (HERE / ("round_%d" % round_num)).exists():
            messagebox.showerror(
                "Round exists",
                "round_%d already exists (%s).\nRounds are incremental — "
                "pick a new round number or move the folder away."
                % (round_num, HERE / ("round_%d" % round_num)))
            return
        self.start_btn.config(state="disabled")
        self.status_var.set("round_%d: picking %d samples and rendering…"
                            % (round_num, n))
        self._log("starting round_%d: %d samples from %s (speed %.2f, min "
                  "words %d)" % (round_num, n, corpus, ls, min_words))
        self.worker = threading.Thread(
            target=self._work,
            args=(corpus, n, round_num, ls, min_words), daemon=True)
        self.worker.start()
        self.root.after(150, self._poll)

    def _work(self, corpus, n, round_num, ls, min_words):
        try:
            rd = core.run_round(corpus, n, round_num, ls,
                                min_words=min_words,
                                log=lambda s: self.q.put(("log", s)))
            self.q.put(("done", rd))
        except Exception as e:                     # noqa: BLE001
            self.q.put(("error", str(e)))

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self._log(payload)
                elif kind == "done":
                    self.round_dir = payload
                    self._build_ear_panel(payload)
                    self.start_btn.config(state="normal")
                    self.status_var.set("round complete — listen and "
                                        "comment, then Generate Report")
                    self._log("round complete: %s" % payload)
                elif kind == "error":
                    messagebox.showerror("Round failed", payload)
                    self.start_btn.config(state="normal")
                    self.status_var.set("Round failed — see log")
        except queue.Empty:
            pass
        if self.worker and self.worker.is_alive():
            self.root.after(150, self._poll)

    def _log(self, line):
        self.log.config(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def _play(self, path: Path):
        winsound.PlaySound(str(path),
                           winsound.SND_FILENAME | winsound.SND_ASYNC)

    # ---- ear-test panel ----
    def _build_ear_panel(self, rd: Path):
        if self.ear_frame is not None:
            self.ear_frame.destroy()
        outer = ttk.LabelFrame(
            self.root, padding=6,
            text="Ear test — Play Orig / Play Gen, comment per sample "
                 "(blank = OK)")
        outer.pack(fill="both", expand=True, padx=8, pady=6)
        canvas = tk.Canvas(outer, height=300)
        sb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        sel = json.loads((rd / "selection.json").read_text(
            encoding="utf-8"))
        comments = core.read_comments(rd)
        self.ear_rows = []
        ttk.Button(inner, text="Save Comments (blank = OK)",
                   command=self._save_comments).grid(
            row=0, column=0, columnspan=5, sticky="w", pady=4)
        for row in sel["rows"]:
            i, lang, text = row["idx"], row["lang"], row["text"]
            orig = rd / "ears_test" / ("wav%d_orig.wav" % i)
            gen = rd / "ears_test" / ("wav%d_generated.wav" % i)
            ttk.Label(inner, text="wav%d (%s)" % (i, lang),
                      width=11).grid(row=i, column=0, sticky="w",
                                     padx=2, pady=1)
            ttk.Label(inner, text=text[:44], width=44).grid(
                row=i, column=1, sticky="w")
            ttk.Button(inner, text="Play Orig", width=9,
                       command=lambda p=orig: self._play(p)).grid(
                row=i, column=2, padx=2)
            ttk.Button(inner, text="Play Gen", width=9,
                       command=lambda p=gen: self._play(p)).grid(
                row=i, column=3, padx=2)
            ent = ttk.Entry(inner, width=46)
            if i in comments and comments[i] != "OK":
                ent.insert(0, comments[i])
            ent.grid(row=i, column=4, padx=4)
            self.ear_rows.append((i, ent))
        self.ear_frame = outer

    def _save_comments(self, silent=False):
        if not self.ear_rows or self.round_dir is None:
            return
        for i, ent in self.ear_rows:
            core.save_comment(self.round_dir, i, ent.get())
        if not silent:
            self.status_var.set("comments saved (blank = OK)")
            self._log("comments saved")

    # ---- reports ----
    def _round_from_field(self):
        try:
            round_num = int(self.round_var.get())
        except ValueError:
            messagebox.showerror("Input", "Round # must be a whole number")
            return None
        rd = HERE / ("round_%d" % round_num)
        if not rd.exists():
            messagebox.showerror("Not found",
                                 "round_%d does not exist — run it first "
                                 "or fix the Round # box" % round_num)
            return None
        return rd

    def _view_report(self):
        rd = self._round_from_field()
        if rd is None:
            return
        try:
            text = core.view_report(rd)
        except RuntimeError as e:
            messagebox.showerror("Not ready", str(e))
            return
        win = tk.Toplevel(self.root)
        win.title("Tech report + comments — round_%s" % rd.name)
        win.geometry("1020x640")
        st = scrolledtext.ScrolledText(win, width=120, height=42,
                                       wrap="word",
                                       font=("Consolas", 9))
        st.insert("1.0", text)
        st.config(state="disabled")
        st.pack(fill="both", expand=True)

    def _generate_report(self):
        rd = self._round_from_field()
        if rd is None:
            return
        if not (rd / "metrics.jsonl").exists():
            messagebox.showerror("Not ready", "No metrics in %s — run "
                                              "this round first" % rd)
            return
        if self.round_dir == rd:
            self._save_comments(silent=True)
        try:
            out = core.generate_final_report(rd)
        except RuntimeError as e:
            messagebox.showerror("Not ready", str(e))
            return
        messagebox.showinfo("Final report", "Written: %s" % out)

    def _open_round(self):
        rd = self._round_from_field()
        if rd is not None:
            os.startfile(str(rd))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cli", action="store_true",
                    help="headless: run a round and exit")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS)
                    if DEFAULT_CORPUS.is_dir() else None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--round", type=int, default=0, dest="round_num")
    ap.add_argument("--ls", type=float, default=1.20)
    ap.add_argument("--min-words", type=int, default=0,
                    help="keep only corpus rows with >= this many words "
                         "(0 = any); ~12 for long-wave rounds")
    ap.add_argument("--smoke", action="store_true",
                    help="GUI smoke: open and close the window")
    args = ap.parse_args()

    if args.cli:
        if not args.corpus:
            raise SystemExit("--corpus <dataset root> required")
        rd = core.run_round(args.corpus, args.n, args.round_num, args.ls,
                            min_words=args.min_words)
        print("tech report: %s" % (rd / "tech_report.md"))
        return

    root = tk.Tk()
    app = App(root)                        # noqa: F841
    if args.smoke:
        root.after(400, root.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()
