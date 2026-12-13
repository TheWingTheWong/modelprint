// Fingerprint own-made quantizations and record the raw-row hash of the Q8_0 file.
import { writeFile } from 'node:fs/promises';
import { fileSource } from '../src/source.ts';
import { openFile } from '../src/model.ts';
import { fingerprint } from '../src/fingerprint.ts';
import { toJSON } from '../src/fpio.ts';
import { rawHash } from './rawhash.ts';

const [id, sha, dir, out, ...specs] = process.argv.slice(2);
const files: Record<string, unknown> = {};
let q8hash = '';
for (const spec of specs) {
  const [type, file] = spec.split(':');
  const path = `${dir}/${file}`;
  const m = await openFile(await fileSource(path));
  files[type] = { A: toJSON(await fingerprint(m, 'A')), B: toJSON(await fingerprint(m, 'B')) };
  if (type === 'Q8_0') q8hash = (await rawHash(path)).hash;
}
await writeFile(`${out}/fps.json`, JSON.stringify({ parent: id, sha, converter: 'llama.cpp convert_hf_to_gguf.py @196ccf4 + llama-quantize (brew llama.cpp 1.1.0)', q8RawHash: q8hash, files }));
console.log(`${id}: ${Object.keys(files).length} files fingerprinted, Q8_0 raw hash ${q8hash.slice(0, 16)}`);
