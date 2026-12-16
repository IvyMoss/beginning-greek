# Rebuilding the audio

`node tools/build-audio.js` regenerates every clip in `audio/` and `audio/index.js` from the Greek in
`index.html`. Run it after adding Greek words to the page.

## Setup (once)

Needs node, ffmpeg and Python 3.10 or 3.11.

    python3.11 -m venv .venv-audio
    .venv-audio/bin/pip install -r tools/requirements-audio.txt
    PYTHON=.venv-audio/bin/python node tools/build-audio.js

The first run downloads the voice (about 60 MB) and the aligner (about 1.2 GB) from Hugging Face.

Options: `--list` prints each clip's key and phones, `--only=lo1-gos,nous2` rebuilds just those clips.

## How it works

1. The `PRON` block in `index.html` turns Greek into syllables, a respelling for the “Said” column, an
   audio key and IPA phones with the pitch of each mora. Words whose α, ι or υ is long without a
   circumflex to show it are listed in `PRON_LEN`; add new ones there.
2. `tools/attic_voice.py` has a Piper voice read the IPA, finds each phone with a phoneme recognizer,
   and rewrites the pitch with Praat: low morae level, the accented mora about a fourth to a fifth
   higher.
3. A file in `tools/recordings/` named after a clip's key (for example `the-os1.mp3`) is used instead
   of the synthetic voice. Put human recordings there, and credit them in `audio/CREDITS.md`.

To try a different Piper voice, set `ATTIC_VOICE` to its path in rhasspy/piper-voices, for example
`it/it_IT/paola/medium/it_IT-paola-medium.onnx` (CC0, but it has no ü sound for υ).
