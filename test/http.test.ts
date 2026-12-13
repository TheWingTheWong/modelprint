import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { HttpSource } from '../src/source.ts';
import { pickFiles, parseRef } from '../src/hf.ts';

const data = new Uint8Array(10000).map((_, i) => (i * 7) & 255);

test('HttpSource: ranges, servers that ignore Range, retry on 503, no retry on 404', async () => {
  let hits = 0;
  const srv = createServer((req, res) => {
    hits++;
    if (req.url === '/flaky' && hits % 2 === 1) { res.writeHead(503); res.end(); return; }
    if (req.url === '/missing') { res.writeHead(404); res.end(); return; }
    const m = /bytes=(\d+)-(\d+)/.exec(req.headers.range ?? '');
    if (req.url === '/norange' || !m) { res.writeHead(200); res.end(Buffer.from(data)); return; }
    const a = +m[1], b = Math.min(+m[2], data.length - 1);
    res.writeHead(206, { 'Content-Range': `bytes ${a}-${b}/${data.length}` });
    res.end(Buffer.from(data.subarray(a, b + 1)));
  });
  await new Promise<void>((r) => srv.listen(0, r));
  const port = (srv.address() as { port: number }).port;
  try {
    const s = new HttpSource(`http://127.0.0.1:${port}/ok`);
    assert.deepEqual([...(await s.read(100, 5))], [...data.subarray(100, 105)]);
    assert.equal(s.bytesRead, 5);
    assert.deepEqual([...(await new HttpSource(`http://127.0.0.1:${port}/norange`).read(9000, 3))], [...data.subarray(9000, 9003)]);
    assert.deepEqual([...(await new HttpSource(`http://127.0.0.1:${port}/flaky`).read(0, 4))], [...data.subarray(0, 4)]);
    const before = hits;
    await assert.rejects(new HttpSource(`http://127.0.0.1:${port}/missing`).read(0, 4), /HTTP 404/);
    assert.equal(hits - before, 1);
  } finally {
    srv.close();
  }
});

test('pickFiles prefers F16/Q8_0 GGUF, groups split files, reads torch .bin repos, detects adapters', () => {
  const s = (n: string[]) => n.map((rfilename) => ({ rfilename }));
  assert.deepEqual(pickFiles(s(['m-Q4_K_M.gguf', 'm-Q8_0.gguf', 'm-IQ2_XS.gguf', 'mmproj-F16.gguf'])), { kind: 'gguf', files: ['m-Q8_0.gguf'], quant: 'Q8_0' });
  assert.deepEqual(pickFiles(s(['x/m-Q4_K_M-00002-of-00002.gguf', 'x/m-Q4_K_M-00001-of-00002.gguf'])), { kind: 'gguf', files: ['x/m-Q4_K_M-00001-of-00002.gguf', 'x/m-Q4_K_M-00002-of-00002.gguf'], quant: 'Q4_K_M' });
  assert.deepEqual(pickFiles(s(['adapter_model.safetensors', 'adapter_config.json'])), { kind: 'adapter' });
  assert.deepEqual(pickFiles(s(['model-00002-of-00002.safetensors', 'model-00001-of-00002.safetensors'])), { kind: 'safetensors', files: ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'] });
  assert.deepEqual(pickFiles(s(['pytorch_model.bin'])), { kind: 'torch', files: ['pytorch_model.bin'] });
  assert.equal(pickFiles(s(['weights.pt'])).kind, 'none');
});

test('parseRef understands ids, revisions, files and URLs', () => {
  assert.deepEqual(parseRef('Qwen/Qwen2.5-0.5B'), { id: 'Qwen/Qwen2.5-0.5B', rev: 'main', file: undefined });
  assert.deepEqual(parseRef('a/b@abc123'), { id: 'a/b', rev: 'abc123', file: undefined });
  assert.deepEqual(parseRef('a/b:x-Q4_K_M.gguf'), { id: 'a/b', rev: 'main', file: 'x-Q4_K_M.gguf' });
  assert.deepEqual(parseRef('https://huggingface.co/a/b/resolve/main/f%20g.gguf'), { id: 'a/b', rev: 'main', file: 'f g.gguf' });
  assert.deepEqual(parseRef('https://huggingface.co/a/b'), { id: 'a/b', rev: 'main', file: undefined });
});
