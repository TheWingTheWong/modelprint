// modelprint in the browser: range-reads weights straight from the Hugging Face CDN (or a local file).
import { repoInfo, pickFiles, openRepo, parseRef, type Sibling } from '../src/hf.ts';
import { BlobSource } from '../src/source.ts';
import { openFile } from '../src/model.ts';
import { fingerprint, compare, normSig, type Fingerprint } from '../src/fingerprint.ts';
import { identify, type Verdict, type Ref } from '../src/match.ts';
import { parseDb } from '../src/refs.ts';
import { describe, fmtDist } from '../src/report.ts';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const input = $<HTMLInputElement>('ref');
const fileSel = $<HTMLSelectElement>('file');
const status = $('status');
const out = $('out');
let index: { sigs: Record<string, string>; count: number } | undefined;

function esc(s: string) { return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!); }
function setStatus(s: string) { status.textContent = s; }

async function refsFor(sig: string): Promise<Ref[]> {
  index ??= await (await fetch('refs/index.json')).json();
  const f = index!.sigs[normSig(sig)];
  if (!f) return [];
  return parseDb(await (await fetch(`refs/${f}`)).text()).refs;
}

const BADGE: Record<string, [string, string]> = {
  exact: ['same checkpoint (at the probed slices)', 'ok'], ambiguous: ['same family, sibling not separable', 'warn'], derived: ['related to, but not the same as:', 'info'],
  merge: ['blend of two references', 'info'], unrelated: ['shares no weights with any reference', 'bad'], 'no-comparable-reference': ['no same-shape reference', 'muted'],
};

function render(label: string, fp: Fingerprint, v: Verdict, ms: number) {
  const [badge, cls] = BADGE[v.status];
  const rows = v.related.length ? v.related.slice(0, 10) : v.best ? [v.best] : [];
  const bar = (c: number) => `<span class="bar"><span style="width:${Math.max(0, c) * 100}%"></span></span>`;
  const top = rows.slice(0, 3).map((c) => ({ c, cmp: compare(fp, c.ref.fp) }));
  out.innerHTML = `
  <div class="card">
    <div class="label">${esc(label)}</div>
    <div class="meta">${fp.format.toUpperCase()}${fp.fileType ? ' ' + fp.fileType : ''} · ${fp.slices.length} slices · ${(fp.bytesRead / 1e6).toFixed(2)} MB read · ${(ms / 1000).toFixed(1)} s · compared with ${v.comparable} same-shape references</div>
    <div class="verdict ${cls}"><b>${badge}</b>${v.best && v.status !== 'unrelated' ? ` <code>${esc(v.best.ref.id)}</code>` : ''}</div>
    <p>${describe(v).map(esc).join('<br>')}</p>
    ${rows.length ? `<table><thead><tr><th>reference (pinned)</th><th>cosine</th><th></th><th>distance</th></tr></thead><tbody>
      ${rows.map((c) => `<tr><td><a href="https://huggingface.co/${esc(c.ref.id)}/tree/${c.ref.sha}" target="_blank">${esc(c.ref.id)}</a> <span class="sha">@${c.ref.sha.slice(0, 7)}</span></td><td class="num">${c.cos.toFixed(4)}</td><td>${bar(c.cos)}</td><td class="num">${fmtDist(c.dist)}</td></tr>`).join('')}
    </tbody></table>` : ''}
    ${top.length ? `<details><summary>per-slice cosines</summary><table class="slices"><thead><tr><th>slice</th>${top.map((t) => `<th>${esc(t.c.ref.id.split('/')[1])}</th>`).join('')}</tr></thead><tbody>
      ${fp.slices.map((s, i) => `<tr><td>${esc(s.key)} <span class="sha">L${s.layer} ${s.rows}x${s.cols} ${s.storage}</span></td>${top.map((t) => `<td class="num">${t.cmp.perSlice[i]?.cos.toFixed(4) ?? ''}</td>`).join('')}</tr>`).join('')}
    </tbody></table></details>` : ''}
    <div class="noise">expected distance from quantization alone: ${fmtDist(v.noise)} · sibling separation: ${Number.isFinite(v.z) && v.z ? v.z.toFixed(1) + ' standard errors' : 'n/a'}</div>
  </div>`;
}

async function run(model: Awaited<ReturnType<typeof openFile>>, label: string, t0: number) {
  if (model.unsupported) throw new Error(model.unsupported);
  setStatus('reading weight slices…');
  const fp = await fingerprint(model);
  setStatus('comparing with references…');
  const refs = (await refsFor(fp.sig)).filter((r) => !label.startsWith(`${r.id}@`));
  render(label, fp, identify(fp, refs), performance.now() - t0);
  setStatus('');
}

async function listFiles() {
  const { id, rev, file } = parseRef(input.value.trim());
  fileSel.innerHTML = '';
  if (!id.includes('/')) return;
  try {
    const info = await repoInfo(id, rev);
    const pick = pickFiles(info.siblings);
    const ggufs = info.siblings.filter((s: Sibling) => s.rfilename.endsWith('.gguf') && !/mmproj/i.test(s.rfilename)).map((s) => s.rfilename);
    const opts = pick.kind === 'safetensors' ? ['(safetensors)'] : ggufs;
    const chosen = file ?? (pick.kind === 'gguf' ? pick.files[0] : opts[0]);
    fileSel.innerHTML = opts.map((o) => `<option ${o === chosen ? 'selected' : ''}>${esc(o)}</option>`).join('');
    fileSel.hidden = opts.length < 2;
  } catch { fileSel.hidden = true; }
}

async function identifyRemote() {
  out.innerHTML = '';
  const t0 = performance.now();
  try {
    const { id, rev } = parseRef(input.value.trim());
    setStatus(`resolving ${id}…`);
    const f = fileSel.value && fileSel.value !== '(safetensors)' ? fileSel.value : undefined;
    const r = await openRepo(id, rev, {}, f);
    if (!r.model) throw new Error(r.pick.kind === 'none' ? r.pick.reason : r.pick.kind === 'adapter' ? 'LoRA adapter only: no full weights to fingerprint' : 'nothing to read');
    const label = `${r.info.id}@${r.info.sha.slice(0, 7)}${r.pick.kind === 'gguf' ? ' · ' + r.pick.files[0].split('/').pop() : ''}`;
    history.replaceState(null, '', `#${encodeURIComponent(input.value.trim())}${f ? '|' + encodeURIComponent(f) : ''}`);
    await run(r.model, label, t0);
  } catch (e) { setStatus(String((e as Error).message ?? e)); }
}

$('go').addEventListener('click', identifyRemote);
input.addEventListener('change', listFiles);
input.addEventListener('keydown', (e) => { if (e.key === 'Enter') listFiles().then(identifyRemote); });
$<HTMLInputElement>('local').addEventListener('change', async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (!f) return;
  out.innerHTML = '';
  const t0 = performance.now();
  try { await run(await openFile(new BlobSource(f, f.name)), f.name, t0); } catch (err) { setStatus(String((err as Error).message ?? err)); }
});
for (const a of document.querySelectorAll<HTMLAnchorElement>('a.ex')) a.addEventListener('click', async (e) => {
  e.preventDefault();
  input.value = a.dataset.ref!;
  await listFiles();
  if (a.dataset.file) fileSel.value = a.dataset.file;
  identifyRemote();
});
if (location.hash.length > 1) {
  const [r, f] = location.hash.slice(1).split('|').map(decodeURIComponent);
  input.value = r;
  listFiles().then(() => { if (f) fileSel.value = f; identifyRemote(); });
}
