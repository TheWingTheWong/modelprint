// Freeze the census input: the N most-downloaded GGUF repos and N most-downloaded text-generation
// safetensors repos on the Hugging Face Hub at crawl time. census.ts runs on this frozen list.
import { writeFile } from 'node:fs/promises';

const N = Number(process.argv[2] ?? 1000);
async function list(filter: string, n: number) {
  const out: any[] = [];
  let url: string | null = `https://huggingface.co/api/models?${filter}&sort=downloads&direction=-1&limit=${Math.min(n, 1000)}`;
  while (url && out.length < n) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${res.status} ${url}`);
    out.push(...(await res.json()));
    const link = res.headers.get('link');
    url = link?.match(/<([^>]+)>;\s*rel="next"/)?.[1] ?? null;
  }
  return out.slice(0, n);
}
const created = new Date().toISOString();
const gguf = await list('filter=gguf', N);
const st = await list('filter=text-generation&filter=safetensors', N);
const seen = new Set<string>();
const repos = [];
for (const [kind, arr] of [['gguf', gguf], ['safetensors', st]] as const)
  for (const m of arr) {
    if (seen.has(m.id)) continue;
    seen.add(m.id);
    repos.push({ id: m.id, kind, downloads: m.downloads, likes: m.likes, createdAt: m.createdAt, declared: (m.tags as string[]).filter((t) => t.startsWith('base_model:')) });
  }
await writeFile(new URL('./census-input.json', import.meta.url), JSON.stringify({ created, n: N, filters: ['filter=gguf', 'filter=text-generation&filter=safetensors'], sort: 'downloads', repos }, null, 0));
console.log(`${repos.length} repos frozen at ${created}`);
