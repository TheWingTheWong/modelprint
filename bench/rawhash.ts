// sha256 of the raw stored bytes of the probe rows (sets A and B) of GGUF files: two files with equal
// hashes store bit-identical quantized blocks for those rows. Used to verify third-party gold labels.
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { fileSource } from '../src/source.ts';
import { openFile } from '../src/model.ts';
import { openRepo, parseRef } from '../src/hf.ts';
import { probeKeys, ROWS } from '../src/fingerprint.ts';

export async function rawHash(ref: string): Promise<{ label: string; hash: string; types: string[] }> {
  let m;
  let label = ref;
  if (existsSync(ref)) m = await openFile(await fileSource(ref));
  else {
    const { id, rev, file } = parseRef(ref);
    const r = await openRepo(id, rev, {}, file);
    if (!r.model) throw new Error(`${ref}: no model`);
    m = r.model;
    label = `${r.info.id}@${r.info.sha.slice(0, 7)}:${r.pick.kind === 'gguf' ? r.pick.files[0] : ''}`;
  }
  const h = createHash('sha256');
  const types: string[] = [];
  for (const set of ['A', 'B'] as const)
    for (const k of probeKeys(m, set)) {
      const t = m.tensors.get(k.canon)!;
      if (!t.readRaw) throw new Error('raw hashing needs GGUF');
      h.update(k.canon);
      h.update(await t.readRaw(0, Math.min(ROWS, t.rows)));
      types.push(t.storage);
    }
  return { label, hash: h.digest('hex'), types };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  for (const ref of process.argv.slice(2)) {
    const r = await rawHash(ref);
    console.log(r.hash.slice(0, 16), r.types.join(','), r.label);
  }
}
