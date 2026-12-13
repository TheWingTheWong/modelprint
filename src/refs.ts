// Reference database: pinned fingerprints of known checkpoints, loadable in Node and the browser.
import { fromJSON, toJSON } from './fpio.ts';
import type { Ref } from './match.ts';

export interface RefEntry extends Ref {
  /** gated original this entry mirrors, if the weights were read from an ungated mirror */
  mirrorOf?: string;
  mirrorVerified?: boolean;
}

export interface RefDb { version: 1; created: string; refs: RefEntry[] }

export function serializeDb(refs: RefEntry[]): string {
  return JSON.stringify({ version: 1, created: new Date().toISOString(), refs: refs.map((r) => ({ ...r, fp: toJSON(r.fp) })) });
}

export function parseDb(text: string): RefDb {
  const j = JSON.parse(text);
  return { ...j, refs: j.refs.map((r: any) => ({ ...r, fp: fromJSON(r.fp) })) };
}
