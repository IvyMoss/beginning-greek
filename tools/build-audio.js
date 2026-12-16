#!/usr/bin/env node
// Regenerates audio/*.mp3 and audio/index.js from the Greek text in index.html.
// The sounds come from the PRON block in index.html (reconstructed Attic, after W. S. Allen's Vox Graeca,
// with the pitch accent). tools/attic_voice.py speaks them; see tools/AUDIO.md for setup and credits.
//   pip install -r tools/requirements-audio.txt && node tools/build-audio.js
// Options: --list prints each clip's key and phones; --jobs prints the jobs as JSON; --only=key1,key2 rebuilds just those clips.
const fs = require("fs"), path = require("path"), os = require("os"), { execFileSync } = require("child_process");
const root = path.join(__dirname, ".."), out = path.join(root, "audio");
const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
const block = html.match(/\/\* PRON-START[\s\S]*?PRON-END \*\//)[0];
const { pronounce, hearKey, LETTER_GK } = new Function(block + "\nreturn { pronounce, hearKey, LETTER_GK };")();
const jobs = new Map();
// Letters: the sound (consonants with a following α), a pause, then the Greek name.
for (const [g, [name, gk]] of Object.entries(LETTER_GK)) {
  const sound = "αιυ".includes(g) ? pronounce(g + "̄") : pronounce(/[αεηιουω]/.test(g) ? g : g + "α");
  jobs.set("letter-" + name, [sound.units, pronounce(gk).units]);
}
// Every Greek word in the page, plus the multi-word drill prompts. Helper strings of bare letters are skipped.
const text = html.replace(block, "").replace(/^const (CONFUSE|BASES|VOWELS|LATIN_KEYS) .*$/gm, "");
const tokens = [...text.matchAll(/[Ͱ-Ͽἀ-῿][Ͱ-Ͽἀ-῿̀-ͯ]*/g)].map(m => m[0])
  .concat([...text.matchAll(/show: "([^"]+)"/g)].map(m => m[1]));
for (const t of tokens) {
  const key = hearKey(t);
  if (key && !key.startsWith("letter-") && !jobs.has(key)) jobs.set(key, [pronounce(t).units]);
}
if (process.argv.includes("--list")) {
  for (const [k, parts] of jobs) console.log(k + "\t" + parts.map(p => p.map(w => w.map(u => u[0] + (u[1] === "H" ? "́" : "")).join("")).join(" ")).join(" | "));
  process.exit(0);
}
if (process.argv.includes("--jobs")) { console.log(JSON.stringify([...jobs].map(([key, parts]) => ({ key, parts })))); process.exit(0); }
const only = (process.argv.find(a => a.startsWith("--only=")) || "").slice(7).split(",").filter(Boolean);
const todo = [...jobs].filter(([k]) => !only.length || only.includes(k)).map(([key, parts]) => ({ key, parts }));
// Human recordings (tools/recordings/<key>.*) take the place of the synthetic clip for that key.
const recDir = path.join(__dirname, "recordings"), recorded = new Map();
if (fs.existsSync(recDir)) for (const f of fs.readdirSync(recDir)) if (/\.(ogg|oga|wav|mp3|flac)$/.test(f)) recorded.set(f.replace(/\.[^.]+$/, ""), path.join(recDir, f));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "grc-"));
const synth = todo.filter(j => !recorded.has(j.key));
execFileSync(process.env.PYTHON || "python3", [path.join(__dirname, "attic_voice.py"), tmp], { input: JSON.stringify(synth), stdio: ["pipe", "inherit", "inherit"] });
fs.mkdirSync(out, { recursive: true });
if (!only.length) for (const f of fs.readdirSync(out)) if (f.endsWith(".mp3") && !jobs.has(f.slice(0, -4))) fs.unlinkSync(path.join(out, f));
for (const { key } of todo) {
  const src = recorded.get(key) || path.join(tmp, key + ".wav");
  // Mono MP3, loudness evened out so clips play at the same volume.
  execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-i", src, "-af", "loudnorm=I=-18:TP=-2,aresample=24000", "-ac", "1", "-b:a", "48k", path.join(out, key + ".mp3")]);
}
fs.writeFileSync(path.join(out, "index.js"), "window.GREEK_AUDIO=" + JSON.stringify([...jobs.keys()].sort()) + ";\n");
// Self-check of each synthetic clip (tools/attic_voice.py): kept in tools/audio-report.json.
const repPath = path.join(__dirname, "audio-report.json");
const old = fs.existsSync(repPath) && only.length ? JSON.parse(fs.readFileSync(repPath, "utf8")) : [];
const fresh = fs.existsSync(path.join(tmp, "report.json")) ? JSON.parse(fs.readFileSync(path.join(tmp, "report.json"), "utf8")) : [];
const merged = new Map(old.map(r => [r.key, r]));
for (const r of fresh) merged.set(r.key, r);
for (const k of recorded.keys()) if (jobs.has(k)) merged.set(k, { key: k, human: true });
fs.writeFileSync(repPath, JSON.stringify([...merged.values()].filter(r => jobs.has(r.key)).sort((a, b) => a.key < b.key ? -1 : 1), null, 1) + "\n");
console.error(`${todo.length} clips written to audio/ (${todo.filter(j => recorded.has(j.key)).length} human recordings)`);
