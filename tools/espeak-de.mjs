// Line-oriented German phonemizer on the eSpeak NG wasm build of npm espeak-ng 1.0.2 (`npm install` in the repo root).
// stdin, one JSON per line:  {"id":..,"text":..}      -> stdout {"id":..,"ipa":..}
//                            {"id":..,"pieces":[..]}  -> stdout {"id":..,"ipas":[..]}
// A batch of pieces is phonemized in one eSpeak run, pieces separated by a blank line (a paragraph break, which
// resets eSpeak's clause state); on the whole training text this gives exactly the per-piece output. If the
// number of output lines does not match, every piece is run on its own.
import { readFileSync } from 'node:fs';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';

const SCRIPT = process.env.ESPEAK_NG_JS || import.meta.resolve('espeak-ng/dist/espeak-ng.js');
const ESpeak = (await import(SCRIPT)).default;
const voice = process.env.ESPEAK_VOICE || 'de';
const FLAGS = ['--phonout', 'out', '--sep=_', '-q', '-b', '1', '--ipa', '-v', voice, '-f', 'in.txt'];

// Compile the 18 MB wasm file once; every run then only instantiates it.
const compiled = await WebAssembly.compile(readFileSync(fileURLToPath(new URL('espeak-ng.wasm', SCRIPT.startsWith('file:') ? SCRIPT : `file://${SCRIPT}`))));
const instantiateWasm = (imports, done) => { WebAssembly.instantiate(compiled, imports).then((i) => done(i, compiled)); return {}; };
let runs = 0;   // reported back, so the caller can replace this process in time
async function run(args, text) {
  runs++;
  const m = await ESpeak({ preRun: [(m) => m.FS.writeFile('in.txt', text)], arguments: args, instantiateWasm,
                           print: () => {}, printErr: () => {} });
  try { return m.FS.readFile('out', { encoding: 'utf8' }); } catch { return ''; }
}
// This wasm build has no IPA for eSpeak's German phoneme UR (short u + r, as in 'durch'); it prints '??'.
const clean = (ipa) => ipa.trim().replaceAll('??', 'ʊɐ');
const one = async (text) => clean(await run(FLAGS, text.replace(/\n*$/, '\n')));

async function many(pieces) {
  if (pieces.length > 1 && pieces.every((p) => p.trim() && !p.includes('\n'))) {
    const lines = (await run(FLAGS, pieces.join('\n\n') + '\n')).split('\n').map((l) => l.trim()).filter(Boolean);
    if (lines.length === pieces.length) return lines.map(clean);
  }
  const out = [];
  for (const p of pieces) out.push(await one(p));
  return out;
}

if (process.argv[2] === '--version') {
  await ESpeak({ arguments: ['--version'], print: (s) => console.log(s) });
  process.exit(0);
}
const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  const { id, text, pieces } = JSON.parse(line);
  const reply = pieces ? { id, ipas: await many(pieces) } : { id, ipa: await one(text) };
  reply.runs = runs;
  process.stdout.write(JSON.stringify(reply) + '\n');
}
