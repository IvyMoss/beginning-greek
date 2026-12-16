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
import json, os, sys, unicodedata, warnings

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
TAKES = int(os.environ.get("ATTIC_TAKES", "8"))  # takes per clip; the one the recognizer hears best is kept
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
        # h is left out here and added afterwards (see add_h): this voice cannot say it.
        w = [[p.replace("r̥", "r"), l] for p, l in units if p != "h"]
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


# Sounds the recognizer may hear for each target sound. Length and aspiration are not scored (the recognizer
# rarely writes them); h is, because the rough breathing matters.
SAME = {"ɛ": "e", "ɔ": "o", "ɪ": "i", "ʊ": "u", "ə": "e", "ʌ": "a", "ɐ": "a", "ɑ": "a", "æ": "e", "ʏ": "y", "ø": "y",
        "g": "ɡ", "ʁ": "r", "ɾ": "r", "ŋ": "n", "θ": "t", "f": "p", "x": "k", "χ": "k", "ç": "k", "ʃ": "s",
        "j": "i", "w": "u", "ɒ": "o", "ɜ": "e"}
SKIP = set("ːʰˈˌ.0123456789\u0329\u032f\u0303\u0325")
VOWEL_SOUNDS = set("aeiouy")


def coarse(s):
    out = []
    for ch in unicodedata.normalize("NFD", s.replace(" ", "")):
        if ch in SKIP:
            continue
        c = SAME.get(ch, ch)
        if not out or out[-1] != c:
            out.append(c)
    return out


def edits(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]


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

    def hear(self, y, sr):
        """Logits and, for each sound heard, (sound, start time in seconds)."""
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
        with torch.no_grad():
            logits = self.model(self.proc(y16, sampling_rate=16000, return_tensors="pt").input_values).logits
        frame = len(y) / sr / logits.shape[1]
        heard = [(self.proc.tokenizer.convert_ids_to_tokens(t), f * frame)
                 for t, (f, _) in merge_tokens(torch.argmax(logits, -1)[0].tolist(), self.blank)]
        return logits, heard

    def score(self, y, sr, words):
        """Share of target sounds the recognizer did not hear as intended (0 = all heard right).
        Drops a stray vowel the voice sometimes puts before a word that starts with a consonant."""
        target = coarse("".join(p for units in words for p, _ in units if p != "h"))
        heard = self.hear(y, sr)[1]
        if len(heard) > 1 and target and target[0] not in VOWEL_SOUNDS:
            first = coarse(heard[0][0])
            if first and first[0] in VOWEL_SOUNDS and coarse(heard[1][0])[:1] != first[:1]:
                cut = max(0, int((heard[1][1] - 0.02) * sr))
                y, heard = y[cut:], heard[1:]
        said = " ".join(h for h, _ in heard)
        return edits(target, coarse(said)) / max(1, len(target)), said, y

    def apply(self, y, sr, words):
        # One token per phone; a split long vowel becomes one long token carrying both morae.
        toks = []
        for units in words:
            start = len(toks)
            h = False
            for p, l in units:
                if p == "h":
                    h = True
                    continue
                if len(toks) > start and l and toks[-1]["lv"] and toks[-1]["p"] == p and len(toks[-1]["lv"]) == 1:
                    toks[-1]["p"] += "ː"
                    toks[-1]["lv"].append(l)
                    continue
                toks.append({"p": p, "lv": [l] if l else [], "h": h})
                h = False
        for t in toks:
            t["id"] = self.token(t["p"])
        lp = torch.log_softmax(self.hear(y, sr)[0], -1)
        target = torch.tensor([[t["id"] for t in toks]], dtype=torch.int32)
        try:
            ali, _ = torchaudio.functional.forced_align(lp, target, blank=self.blank)
        except Exception as e:  # too short to align: leave the voice's own pitch
            print(f"  alignment failed ({e}); pitch left as is", file=sys.stderr)
            return y, ["could not place the accent"]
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
            return y, []
        man = call(snd, "To Manipulation", 0.01, 75, 500)
        tier = call("Create PitchTier", "accent", 0, snd.duration)
        for i, (t, l) in enumerate(pts):
            fall = 1.0 - 0.06 * i / max(1, len(pts) - 1)
            call(tier, "Add point", t, base * (HI if l == "H" else LO) * fall)
        call([tier, man], "Replace pitch tier")
        out = call(man, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
        probs = self.check_pitch(out, sr, toks, spans, frame)
        # The voice (trained on French, which has no h) barely says the rough breathing, so add it:
        # an h is the following vowel whispered, so shape noise with that vowel's resonances.
        for i in range(len(toks) - 1, -1, -1):
            if toks[i].get("h") and spans[i] is not None:
                # The aligner marks a vowel's middle, not its start; at the start of the clip use the onset
                # of sound instead.
                at = onset(out, sr) if i == 0 else int(spans[i][0] * frame * sr)
                out = add_h(out, sr, at)
        return out, probs

    @staticmethod
    def check_pitch(y, sr, toks, spans, frame):
        """Measure the result: is each accented mora clearly above the low ones, and does a long accented
        vowel rise (acute) or fall (circumflex)? Returns a list of problems (empty if the accent is right)."""
        p = parselmouth.Sound(y, sr).to_pitch(time_step=0.005, pitch_floor=75, pitch_ceiling=500)
        def f0(t0, t1):
            v = [p.get_value_at_time(t) for t in np.arange(t0, t1, 0.005)]
            v = [x for x in v if x == x and x > 0]
            return float(np.median(v)) if v else None
        hi, lo, probs = [], [], []
        for t, span in zip(toks, spans):
            if not t["lv"] or span is None:
                continue
            t0, t1 = span[0] * frame, (span[1] + 1) * frame
            if len(t["lv"]) == 1:
                v = f0(t0, t1)
                if v:
                    (hi if t["lv"][0] == "H" else lo).append(v)
            else:
                a, b = f0(t0, (t0 + t1) / 2), f0((t0 + t1) / 2, t1)
                if a and b:
                    if t["lv"] == ["L", "H"] and b < a * 1.05:
                        probs.append("acute on a long vowel does not rise")
                    if t["lv"] == ["H", "L"] and a < b * 1.05:
                        probs.append("circumflex does not fall")
                    hi.append(max(a, b)); lo.append(min(a, b))
        if hi and lo and max(hi) < float(np.mean(lo)) * 1.15:
            probs.append("accented syllable not clearly higher")
        return probs


H_LEVEL = float(os.environ.get("ATTIC_H_LEVEL", "0.25"))
H_LENGTH = float(os.environ.get("ATTIC_H_LENGTH", "0.09"))


def add_h(y, sr, at, length=None):
    """Insert an [h] before sample `at` (a vowel's start): white noise filtered through the vowel's
    spectral envelope (LPC), fading into the vowel."""
    from scipy.signal import lfilter
    seg = y[at: at + int(0.04 * sr)].astype(np.float64)
    if len(seg) < int(0.02 * sr) or not np.any(seg):
        return y
    a = librosa.lpc(seg * np.hanning(len(seg)), order=18)
    n = int((length or H_LENGTH) * sr)
    noise = lfilter([1.0], a, np.random.default_rng(0).standard_normal(n + 400))[400:]
    rms_v = float(np.sqrt(np.mean(seg ** 2)))
    noise *= H_LEVEL * rms_v / max(1e-9, float(np.sqrt(np.mean(noise ** 2))))
    noise *= np.sin(np.linspace(0, np.pi / 2, n)) ** 2  # swells smoothly into the vowel: no burst
    return np.concatenate([y[:at], noise.astype(np.float32), y[at:]])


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


def onset(y, sr):
    """Sample where the sound starts (first 10 ms frame above 10% of the loudest)."""
    hop = int(0.01 * sr)
    rms = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2)) for i in range(0, max(1, len(y) - hop), hop)])
    return int(np.argmax(rms > 0.1 * rms.max())) * hop if len(rms) and rms.max() > 0 else 0


def drop_blip(y, sr):
    """The voice sometimes starts with a short voiced blip, then a gap, then the word (heard as a stray
    vowel, e-logos). Remove it: a voiced burst under 90 ms at the start, followed by 30 ms or more
    of near-silence."""
    hop = int(0.01 * sr)
    rms = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2)) for i in range(0, len(y) - hop, hop)])
    if not len(rms):
        return y
    loud = rms > 0.25 * rms.max()
    on = int(np.argmax(loud))
    off = on
    while off < len(loud) and loud[off]:
        off += 1
    gap = off
    while gap < len(loud) and not loud[gap]:
        gap += 1
    if (off - on) * 0.01 < 0.09 and (gap - off) * 0.01 >= 0.03 and gap < len(loud):
        seg = y[on * hop: max(off, on + 6) * hop]  # at least 60 ms, enough for pitch analysis
        try:
            f = parselmouth.Sound(seg, sr).to_pitch(time_step=0.005, pitch_floor=75, pitch_ceiling=500).selected_array["frequency"]
        except parselmouth.PraatError:
            return y
        if len(f) and np.mean(f > 0) >= 0.5:
            cut = off * hop + int(0.01 * sr)
            return np.concatenate([np.zeros(int(0.05 * sr), dtype=y.dtype), y[cut:]])
    return y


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
    report = []
    for job in jobs:
        pieces, worst, heard_all, pitch_all = [], 0.0, [], []
        for words in job["parts"]:
            ipa = piper_ipa(words)
            # Several takes (the voice varies a little each time); keep the one heard most accurately.
            takes = []
            for _ in range(TAKES):
                y, sr = speak(sess, cfg, ipa)
                if ipa.lstrip("ˈ")[:1] not in VOWELS:  # a vowel-initial word may really start with a short vowel
                    y = drop_blip(y, sr)
                err, heard, y = accent.score(y, sr, words)
                takes.append((err, heard, y))
                if err == 0:
                    break
            err, heard, y = min(takes, key=lambda t: t[0])
            y, probs = accent.apply(y, sr, words)
            y = trim(y, sr)
            worst, heard_all, pitch_all = max(worst, err), heard_all + [heard], pitch_all + probs
            if pieces:
                pieces.append(np.zeros(int(PAUSE * sr), dtype=np.float32))
            pieces.append(y)
        y = np.concatenate(pieces)
        y = 0.9 * y / max(1e-6, np.abs(y).max())
        soundfile.write(os.path.join(outdir, job["key"] + ".wav"), y, sr)
        report.append({"key": job["key"], "sound_errors": round(worst, 2), "heard": " | ".join(heard_all), "pitch": pitch_all})
        print(f"{job['key']}: sound errors {worst:.0%}{'; ' + '; '.join(pitch_all) if pitch_all else ''}", file=sys.stderr)
    json.dump(report, open(os.path.join(outdir, "report.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
