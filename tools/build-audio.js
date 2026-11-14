#!/usr/bin/env node
// Regenerates audio/*.mp3 and audio/index.js from the Greek text in index.html.
// The sound values come from the PRON block in index.html (Erasmian, stress on the accented syllable).
// Needs node, ffmpeg and text2wav (eSpeak NG compiled to WebAssembly):
//   npm i --no-save text2wav && node tools/build-audio.js
const fs = require("fs"), path = require("path"), os = require("os"), { execFileSync } = require("child_process");
const text2wav = require("text2wav");
const root = path.join(__dirname, ".."), out = path.join(root, "audio");
const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
const block = html.match(/\/\* PRON-START[\s\S]*?PRON-END \*\//)[0];
const { pronounce, hearKey, LETTER_GK } = new Function(block + "\nreturn { pronounce, hearKey, LETTER_GK };")();
const say = p => p.ph.map(x => `[[${x}]]`).join(" ");
const jobs = new Map();
// Letters: the sound (consonants with a following a), a pause, then the Greek name.
for (const [g, [name, gk]] of Object.entries(LETTER_GK)) {
  const v = pronounce(g), sound = v ? { ph: [v.ph[0] + ("αιυ".includes(g) ? ":" : "")] } : pronounce(g + "α");
  jobs.set("letter-" + name, `${say(sound)}, ${say(pronounce(gk))}`);
}
// Every Greek word in the page, plus the multi-word drill prompts. Helper strings of bare letters are skipped.
const text = html.replace(block, "").replace(/^const (CONFUSE|BASES|VOWELS|LATIN_KEYS) .*$/gm, "");
const tokens = [...text.matchAll(/[Ͱ-Ͽἀ-῿][Ͱ-Ͽἀ-῿̀-ͯ]*/g)].map(m => m[0])
  .concat([...text.matchAll(/show: "([^"]+)"/g)].map(m => m[1]));
for (const t of tokens) {
  const key = hearKey(t);
  if (key && !key.startsWith("letter-") && !jobs.has(key)) jobs.set(key, say(pronounce(t)));
}
(async () => {
  fs.mkdirSync(out, { recursive: true });
  const wavPath = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "grc-")), "clip.wav");
  for (const [key, phon] of jobs) {
    fs.writeFileSync(wavPath, await text2wav(phon, "-v", "grc", "-s", "125"));
    execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-i", wavPath, "-ac", "1", "-b:a", "48k", path.join(out, key + ".mp3")]);
  }
  fs.writeFileSync(path.join(out, "index.js"), "window.GREEK_AUDIO=" + JSON.stringify([...jobs.keys()].sort()) + ";\n");
  if (process.argv.includes("--list")) for (const [k, v] of jobs) console.log(k + "\t" + v);
  console.error(jobs.size + " clips written to audio/");
})();
