#!/usr/bin/env python3
"""Speak reconstructed Attic Greek with an open-source neural voice and impose the pitch accent.

Called by tools/build-audio.js, which sends jobs as JSON on stdin:
  [{"key": "lo1-gos", "parts": [ [ [["l",""],["o","H"],["ɡ",""],["o","L"],["s",""]] ] ]}, ...]
A job has one or more parts (said with a short pause between them); a part is a list of words; a word is a
list of [IPA phone, pitch] where pitch is "H" (high mora), "L" (low mora) or "" (consonant). A long vowel
with an accent arrives as two phones, one per mora.

Steps for each part:
  1. Piper (VITS) voice reads the IPA. The model is an ordinary Piper voice; Piper voices take IPA phonemes.
  2. A wav2vec2 phoneme recognizer finds where each phone is (CTC forced alignment).
  3. Praat rewrites the pitch: low morae on one level, the accented mora about a fourth to a fifth higher,
     with a gentle fall across the word. A circumflex comes out as a rise and fall, an acute on a long
     vowel as a rise.
Writes <outdir>/<key>.wav.
"""
import json, os, sys, warnings

warnings.filterwarnings("ignore")
import numpy as np
import onnxruntime as ort
import soundfile
import torch
import torchaudio
import librosa
import parselmouth
from parselmouth.praat import call
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

VOICE = os.environ.get("ATTIC_VOICE", "fr/fr_FR/siwis/medium/fr_FR-siwis-medium.onnx")
ALIGNER = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
HI, LO = 1.30, 0.95          # pitch of high and low morae, relative to the voice's median
PAUSE = 0.35                 # seconds between the parts of a job (a letter's sound, then its name)
SPEED = 1.15                 # Piper length scale: above 1 is slower, which suits learners
VOWELS = set("aeiouyɛɔ")


def load_voice():
    onnx = hf_hub_download("rhasspy/piper-voices", VOICE)
    cfg = json.load(open(hf_hub_download("rhasspy/piper-voices", VOICE + ".json")))
    return ort.InferenceSession(onnx, providers=["CPUExecutionProvider"]), cfg


def piper_ipa(words):
    """IPA string for Piper: stress mark before the accented syllable (the voice expects one per word),
    split long vowels joined back into one long vowel. Pitch itself is set later by Praat."""
    out = []
    for units in words:
        w = [[p.replace("r̥", "r"), l] for p, l in units]
        hi = next((i for i, (p, l) in enumerate(w) if l == "H"), None)
        if hi is not None:
            j = hi
            while j > 0 and w[j - 1][0][0] in VOWELS and w[j - 1][1]:
                j -= 1
            k, c = j, 0
            while k > 0 and w[k - 1][0][0] not in VOWELS and c < 2:
                k, c = k - 1, c + 1
            w.insert(k, ["ˈ", ""])
        merged = []
        for p, l in w:
            if merged and l and merged[-1][1] and p == merged[-1][0] and p in VOWELS:
                merged[-1][0] = p + "ː"
                continue
            merged.append([p, l])
        out.append("".join(p for p, _ in merged))
    return " ".join(out)


def speak(sess, cfg, ipa):
    m, inf = cfg["phoneme_id_map"], cfg["inference"]
    ids = list(m["^"]) + list(m["_"])
    for ch in ipa:
        if ch in m:
            ids += list(m[ch]) + list(m["_"])
        else:
            print(f"  phone {ch!r} not in voice, skipped", file=sys.stderr)
    ids += list(m["$"])
    audio = sess.run(None, {
        "input": np.array([ids], dtype=np.int64),
        "input_lengths": np.array([len(ids)], dtype=np.int64),
        "scales": np.array([inf["noise_scale"] * 0.8, SPEED, inf["noise_w"] * 0.8], dtype=np.float32),
    })[0].squeeze()
    return audio.astype(np.float32), cfg["audio"]["sample_rate"]


class Accent:
    def __init__(self):
        self.proc = Wav2Vec2Processor.from_pretrained(ALIGNER)
        self.model = Wav2Vec2ForCTC.from_pretrained(ALIGNER).eval()
        self.vocab = self.proc.tokenizer.get_vocab()
        self.blank = self.vocab["<pad>"]

    def token(self, p):
        v = self.vocab
        for cand in (p, p.replace("r̥", "r"), p.rstrip("ʰ"), p.rstrip("ː"), p[0]):
            if cand in v:
                return v[cand]
        return v["<unk>"]

    def apply(self, y, sr, words):
        # One token per phone; a split long vowel becomes one long token carrying both morae.
        toks = []
        for units in words:
            start = len(toks)
            for p, l in units:
                if len(toks) > start and l and toks[-1]["lv"] and toks[-1]["p"] == p and len(toks[-1]["lv"]) == 1:
                    toks[-1]["p"] += "ː"
                    toks[-1]["lv"].append(l)
                    continue
                toks.append({"p": p, "lv": [l] if l else []})
        for t in toks:
            t["id"] = self.token(t["p"])
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
        with torch.no_grad():
            logits = self.model(self.proc(y16, sampling_rate=16000, return_tensors="pt").input_values).logits
        lp = torch.log_softmax(logits, -1)
        target = torch.tensor([[t["id"] for t in toks]], dtype=torch.int32)
        try:
            ali, _ = torchaudio.functional.forced_align(lp, target, blank=self.blank)
        except Exception as e:  # too short to align: leave the voice's own pitch
            print(f"  alignment failed ({e}); pitch left as is", file=sys.stderr)
            return y
        spans = [None] * len(toks)
        for t, (tok, ts) in zip(range(len(toks)), merge_tokens(ali[0].tolist(), self.blank)):
            spans[t] = ts
        frame = len(y) / sr / lp.shape[1]
        snd = parselmouth.Sound(y, sr)
        f0 = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=500).selected_array["frequency"]
        base = float(np.median(f0[f0 > 0])) if (f0 > 0).any() else 180.0
        pts = []
        for t, span in zip(toks, spans):
            if not t["lv"] or span is None:
                continue
            t0, t1 = span[0] * frame, (span[1] + 1) * frame
            if len(t["lv"]) == 1:
                pts += [(t0 + 0.3 * (t1 - t0), t["lv"][0]), (t0 + 0.7 * (t1 - t0), t["lv"][0])]
            else:
                pts += [(t0 + 0.1 * (t1 - t0), t["lv"][0]), (t1 - 0.2 * (t1 - t0), t["lv"][1])]
        if not pts:
            return y
        man = call(snd, "To Manipulation", 0.01, 75, 500)
        tier = call("Create PitchTier", "accent", 0, snd.duration)
        for i, (t, l) in enumerate(pts):
            fall = 1.0 - 0.06 * i / max(1, len(pts) - 1)
            call(tier, "Add point", t, base * (HI if l == "H" else LO) * fall)
        call([tier, man], "Replace pitch tier")
        return call(man, "Get resynthesis (overlap-add)").values[0].astype(np.float32)


def merge_tokens(ali, blank):
    """Frame-level CTC path -> [(token, (first_frame, last_frame))] in order."""
    out, prev = [], blank
    for f, a in enumerate(ali):
        if a == blank:
            prev = blank
            continue
        if a == prev:
            out[-1][1][1] = f
        else:
            out.append((a, [f, f]))
        prev = a
    return out


def trim(y, sr):
    """Cut leading and trailing silence, keeping quiet sounds such as h; fade the ends."""
    idx = np.where(np.abs(y) > 0.004 * np.abs(y).max())[0]
    if len(idx):
        pad = int(0.08 * sr)
        y = y[max(0, idx[0] - pad): idx[-1] + pad]
    n = min(len(y) // 4, int(0.01 * sr))
    if n:
        y[:n] *= np.linspace(0, 1, n)
        y[-n:] *= np.linspace(1, 0, n)
    return y


def main():
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    jobs = json.load(sys.stdin)
    sess, cfg = load_voice()
    accent = Accent()
    for job in jobs:
        pieces = []
        for words in job["parts"]:
            y, sr = speak(sess, cfg, piper_ipa(words))
            y = trim(accent.apply(y, sr, words), sr)
            if pieces:
                pieces.append(np.zeros(int(PAUSE * sr), dtype=np.float32))
            pieces.append(y)
        y = np.concatenate(pieces)
        y = 0.9 * y / max(1e-6, np.abs(y).max())
        soundfile.write(os.path.join(outdir, job["key"] + ".wav"), y, sr)
        print(job["key"], file=sys.stderr)


if __name__ == "__main__":
    main()
