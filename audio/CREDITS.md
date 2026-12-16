# Audio credits

The clips in this folder follow the reconstructed pronunciation of classical Attic Greek described in
W. S. Allen, *Vox Graeca: The Pronunciation of Classical Greek* (3rd ed., Cambridge, 1987): aspirated
θ φ χ, ζ as zd, η as a long open e, ει and ου as single long vowels, a pronounced iota subscript, and a
pitch accent (a rise on the acute, a rise and fall on the circumflex, no rise on the grave).

## Human recordings

These four clips are recordings by Wikimedia Commons user Erutuon, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They were converted to mono MP3 and
loudness-matched; otherwise unchanged. The originals are in `tools/recordings/`.

| Clip | Word | Source |
| --- | --- | --- |
| `kai1.mp3` | καί | [File:Grc-καί.oga](https://commons.wikimedia.org/wiki/File:Grc-%CE%BA%CE%B1%CE%AF.oga) |
| `the-os1.mp3` | θεός | [File:Grc-θεός.ogg](https://commons.wikimedia.org/wiki/File:Grc-%CE%B8%CE%B5%CF%8C%CF%82.ogg) |
| `phy1-sis.mp3` | φύσις | [File:Grc-φύσις.ogg](https://commons.wikimedia.org/wiki/File:Grc-%CF%86%CF%8D%CF%83%CE%B9%CF%82.ogg) |
| `psyy-khee1.mp3` | ψυχή | [File:Grc-ψυχή.ogg](https://commons.wikimedia.org/wiki/File:Grc-%CF%88%CF%85%CF%87%CE%AE.ogg) |

## Synthetic clips

All other clips are synthetic, made by `tools/build-audio.js` (see `tools/AUDIO.md`):

- Voice: the Piper voice “siwis” (medium) from [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices),
  trained on the [SIWIS French Speech Synthesis Database](https://datashare.ed.ac.uk/handle/10283/2353)
  (CC BY 4.0). Piper voices read IPA, so the voice is given Attic sounds directly.
- Pitch accent: phones located with [facebook/wav2vec2-xlsr-53-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft)
  (Apache 2.0), pitch rewritten with [Praat](https://www.fon.hum.uva.nl/praat/) through Parselmouth.
