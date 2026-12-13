// Deep comparison: every layer's attention-output and down projections (first rows of each), canonicalized
// and compared directly (no sketch). Used to back "identical" claims: an edit confined to a few layers
// (some abliteration recipes) cannot hide between the six fingerprint probes.
import type { Model, Role } from './model.ts';
import { canonicalize } from './fingerprint.ts';

export interface LayerDiff { layer: number; role: string; dist: number; storage: [string, string] }

// o and down (what fingerprints use), plus v and q: LoRA adapters commonly touch only q_proj/v_proj.
const ROLES: Role[][] = [['o', 'o_lin', 'o_b'], ['down', 'down_sh', 'down_e0'], ['v'], ['q']];

export async function deepCompare(a: Model, b: Model, rows = 8): Promise<LayerDiff[]> {
  const out: LayerDiff[] = [];
  const n = Math.min(a.nLayers, b.nLayers);
  const jobs: Promise<void>[] = [];
  for (let l = 0; l < n; l++)
    for (const alts of ROLES) {
      // llama.cpp reorders the head layout of linear-attention output projections (ssm_out), so that
      // tensor is only comparable between files of the same format
      // llama.cpp also permutes q rows for RoPE, so q is compared only within one format
      const role = alts.find((r) => ((r !== 'o_lin' && r !== 'q') || a.format === b.format) && a.tensors.has(`L${l}.${r}`) && b.tensors.has(`L${l}.${r}`));
      if (!role) continue;
      const ta = a.tensors.get(`L${l}.${role}`)!, tb = b.tensors.get(`L${l}.${role}`)!;
      if (ta.rows !== tb.rows || ta.cols !== tb.cols) continue;
      jobs.push((async () => {
        const R = Math.min(rows, ta.rows);
        const [x, y] = await Promise.all([ta.read(0, R), tb.read(0, R)]);
        canonicalize(x, R, ta.cols);
        canonicalize(y, R, ta.cols);
        let xy = 0, xx = 0, yy = 0;
        for (let i = 0; i < x.length; i++) { xy += x[i] * y[i]; xx += x[i] * x[i]; yy += y[i] * y[i]; }
        out.push({ layer: l, role, dist: 1 - xy / Math.sqrt(xx * yy), storage: [ta.storage, tb.storage] });
      })());
      if (jobs.length >= 8) { await Promise.all(jobs.splice(0)); }
    }
  await Promise.all(jobs);
  return out.sort((p, q) => p.layer - q.layer || p.role.localeCompare(q.role));
}
