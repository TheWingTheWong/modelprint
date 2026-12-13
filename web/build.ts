// Build the browser bundle: strip TypeScript types from src/*.ts and web/app.ts with Node's built-in
// stripper (no dependencies) and rewrite ".ts" import specifiers to ".js".
import { readdir, readFile, writeFile, mkdir } from 'node:fs/promises';
import { stripTypeScriptTypes } from 'node:module';

const root = new URL('../', import.meta.url);
const out = new URL('web/dist/', root);
await mkdir(new URL('src/', out), { recursive: true });
const BROWSER = ['f16', 'source', 'safetensors', 'gguf', 'quant', 'model', 'hf', 'fingerprint', 'fpio', 'match', 'thresholds', 'refs', 'report', 'torchzip', 'iquant', 'iqgrids'];
const fix = (js: string) => js.replace(/(from\s+['"][^'"]+)\.ts(['"])/g, '$1.js$2').replace(/(import\(\s*['"][^'"]+)\.ts(['"]\s*\))/g, '$1.js$2');
for (const f of (await readdir(new URL('src/', root))).filter((f) => f.endsWith('.ts'))) {
  if (!BROWSER.includes(f.replace(/\.ts$/, ''))) continue;
  const ts = await readFile(new URL(`src/${f}`, root), 'utf8');
  await writeFile(new URL(`src/${f.replace(/\.ts$/, '.js')}`, out), fix(stripTypeScriptTypes(ts, { mode: 'strip' })));
}
const app = await readFile(new URL('web/app.ts', root), 'utf8');
await writeFile(new URL('app.js', out), fix(stripTypeScriptTypes(app, { mode: 'strip' })).replace(/\.\.\/src\//g, './src/'));
console.log('built web/dist');
