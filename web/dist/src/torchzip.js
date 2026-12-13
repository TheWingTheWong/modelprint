// PyTorch .bin checkpoints (torch.save zip format) without executing pickle code.
// The zip is read by range (central directory at the end, tensors stored uncompressed); data.pkl is
// interpreted by a minimal pickle VM that only builds plain values and records GLOBAL/REDUCE calls
// symbolically, then recognizes torch._utils._rebuild_tensor_v2 descriptors. Nothing is ever executed.

                                              
import { decodeBF16, decodeF16, decodeF32 } from './f16.js';

                                                                                                      

function u16(b            , o        ) { return b[o] | (b[o + 1] << 8); }
function u32(b            , o        ) { return (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)) >>> 0; }
function u64(b            , o        ) { return u32(b, o) + u32(b, o + 4) * 2 ** 32; }

async function size(src            )                  {
  // find file size by probing: read a range that ends far beyond EOF is not portable, so use exponential search
  let lo = 0, hi = 1;
  while ((await src.read(hi, 1)).length === 1) { lo = hi; hi *= 2; }
  while (hi - lo > 1) { const m = Math.floor((lo + hi) / 2); if ((await src.read(m, 1)).length === 1) lo = m; else hi = m; }
  return lo + 1;
}

export async function readZipDirectory(src            , fileSize         )                                 {
  const n = fileSize ?? (await size(src));
  const tailLen = Math.min(n, 65557 + 20 + 56);
  const tail = await src.read(n - tailLen, tailLen);
  let eocd = -1;
  for (let i = tail.length - 22; i >= 0; i--) if (u32(tail, i) === 0x06054b50) { eocd = i; break; }
  if (eocd < 0) throw new Error('not a zip file');
  let count = u16(tail, eocd + 10), cdSize = u32(tail, eocd + 12), cdOff = u32(tail, eocd + 16);
  if (cdOff === 0xffffffff || count === 0xffff) {
    const loc = eocd - 20;
    if (loc < 0 || u32(tail, loc) !== 0x07064b50) throw new Error('zip64 locator missing');
    const z64 = u64(tail, loc + 8);
    const rec = await src.read(z64, 56);
    count = u64(rec, 32); cdSize = u64(rec, 40); cdOff = u64(rec, 48);
  }
  const cd = await src.read(cdOff, cdSize);
  const out = new Map                  ();
  for (let p = 0, k = 0; k < count; k++) {
    if (u32(cd, p) !== 0x02014b50) throw new Error('bad central directory');
    const method = u16(cd, p + 10);
    let csize = u32(cd, p + 20), usize = u32(cd, p + 24);
    const nl = u16(cd, p + 28), xl = u16(cd, p + 30), cl = u16(cd, p + 32);
    let localOffset = u32(cd, p + 42);
    const name = new TextDecoder().decode(cd.subarray(p + 46, p + 46 + nl));
    for (let x = p + 46 + nl; x < p + 46 + nl + xl; ) {
      const id = u16(cd, x), len = u16(cd, x + 2);
      if (id === 1) {
        let q = x + 4;
        if (usize === 0xffffffff) { usize = u64(cd, q); q += 8; }
        if (csize === 0xffffffff) { csize = u64(cd, q); q += 8; }
        if (localOffset === 0xffffffff) { localOffset = u64(cd, q); q += 8; }
      }
      x += 4 + len;
    }
    out.set(name, { name, method, csize, usize, localOffset });
    p += 46 + nl + xl + cl;
  }
  return out;
}

async function entryData(src            , e          )                  {
  const h = await src.read(e.localOffset, 30);
  if (u32(h, 0) !== 0x04034b50) throw new Error('bad local header');
  return e.localOffset + 30 + u16(h, 26) + u16(h, 28);
}

// ---- minimal, non-executing pickle VM ----
                                                                                                                                                                                                  
const MARK = { mark: true }         ;

export function unpickle(b            )     {
  const st       = [];
  const memo       = [];
  let p = 0;
  const popMark = () => { let i = st.length - 1; while (i >= 0 && st[i] !== MARK) i--; const items = st.splice(i + 1); st.pop(); return items; };
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const str = (n        ) => { const s = new TextDecoder().decode(b.subarray(p, p + n)); p += n; return s; };
  for (;;) {
    const op = b[p++];
    switch (op) {
      case 0x80: p++; break; // PROTO
      case 0x95: p += 8; break; // FRAME
      case 0x7d: st.push(new Map()); break; // EMPTY_DICT
      case 0x5d: st.push([]); break; // EMPTY_LIST
      case 0x29: st.push({ tuple: [] }); break; // EMPTY_TUPLE
      case 0x28: st.push(MARK); break;
      case 0x58: { const n = dv.getUint32(p, true); p += 4; st.push(str(n)); break; } // BINUNICODE
      case 0x8c: { const n = b[p++]; st.push(str(n)); break; } // SHORT_BINUNICODE
      case 0x55: { const n = b[p++]; st.push(str(n)); break; } // SHORT_BINSTRING
      case 0x54: { const n = dv.getInt32(p, true); p += 4; st.push(str(n)); break; } // BINSTRING
      case 0x43: { const n = b[p++]; st.push(b.slice(p, p + n)); p += n; break; } // SHORT_BINBYTES
      case 0x42: { const n = dv.getUint32(p, true); p += 4; st.push(b.slice(p, p + n)); p += n; break; } // BINBYTES
      case 0x71: memo[b[p++]] = st[st.length - 1]; break; // BINPUT
      case 0x72: memo[dv.getUint32(p, true)] = st[st.length - 1]; p += 4; break; // LONG_BINPUT
      case 0x94: memo.push(st[st.length - 1]); break; // MEMOIZE
      case 0x68: st.push(memo[b[p++]]); break; // BINGET
      case 0x6a: st.push(memo[dv.getUint32(p, true)]); p += 4; break; // LONG_BINGET
      case 0x4a: st.push(dv.getInt32(p, true)); p += 4; break; // BININT
      case 0x4b: st.push(b[p++]); break; // BININT1
      case 0x4d: st.push(dv.getUint16(p, true)); p += 2; break; // BININT2
      case 0x8a: { const n = b[p++]; let v = 0; for (let i = n - 1; i >= 0; i--) v = v * 256 + b[p + i]; if (n && b[p + n - 1] & 0x80) v -= 2 ** (8 * n); p += n; st.push(v); break; } // LONG1
      case 0x47: st.push(dv.getFloat64(p, false)); p += 8; break; // BINFLOAT
      case 0x88: st.push(true); break;
      case 0x89: st.push(false); break;
      case 0x4e: st.push(null); break;
      case 0x74: st.push({ tuple: popMark() }); break; // TUPLE
      case 0x85: st.push({ tuple: [st.pop() ] }); break;
      case 0x86: { const y = st.pop() , x = st.pop() ; st.push({ tuple: [x, y] }); break; }
      case 0x87: { const z = st.pop() , y = st.pop() , x = st.pop() ; st.push({ tuple: [x, y, z] }); break; }
      case 0x6c: st.push(popMark()); break; // LIST
      case 0x64: { const it = popMark(); const m = new Map(); for (let i = 0; i < it.length; i += 2) m.set(it[i], it[i + 1]); st.push(m); break; } // DICT
      case 0x73: { const v = st.pop() , k = st.pop() ; const d = st[st.length - 1]; if (d instanceof Map) d.set(k, v); else if (d && typeof d === 'object' && 'call' in d) { (d       ).items ??= new Map(); (d       ).items.set(k, v); } break; } // SETITEM
      case 0x75: { const it = popMark(); const d = st[st.length - 1]; for (let i = 0; i < it.length; i += 2) { if (d instanceof Map) d.set(it[i], it[i + 1]); else if (d && typeof d === 'object' && 'call' in d) { (d       ).items ??= new Map(); (d       ).items.set(it[i], it[i + 1]); } } break; } // SETITEMS
      case 0x61: { const v = st.pop() ; (st[st.length - 1]        ).push(v); break; } // APPEND
      case 0x65: { const it = popMark(); (st[st.length - 1]        ).push(...it); break; } // APPENDS
      case 0x63: { let e = p; while (b[e] !== 10) e++; const mod = str(e - p); p++; e = p; while (b[e] !== 10) e++; const name = str(e - p); p++; st.push({ global: `${mod}.${name}` }); break; } // GLOBAL
      case 0x93: { const name = st.pop()          , mod = st.pop()          ; st.push({ global: `${mod}.${name}` }); break; } // STACK_GLOBAL
      case 0x52: { const args = st.pop() , fn = st.pop() ; st.push({ call: fn, args }); break; } // REDUCE
      case 0x81: { const args = st.pop() , cls = st.pop() ; st.push({ call: cls, args }); break; } // NEWOBJ
      case 0x62: { const state = st.pop() ; const o = st[st.length - 1]; if (o && typeof o === 'object' && 'call' in o) (o       ).state = state; break; } // BUILD
      case 0x51: st.push({ persid: st.pop()  }); break; // BINPERSID
      case 0x2e: return st.pop() ; // STOP
      default: throw new Error(`unsupported pickle opcode 0x${op?.toString(16)} at ${p - 1}`);
    }
  }
}

                                                                                                                                   

const STORAGE_DTYPE                         = { BFloat16Storage: 'BF16', HalfStorage: 'F16', FloatStorage: 'F32' };
const tup = (v    )       => (v && typeof v === 'object' && 'tuple' in v ? (v                   ).tuple : (v        ));

/** Walk the unpickled state dict and extract tensor descriptors. */
export function tensorsFromState(root    )                {
  const out                = [];
  const dict                          = root instanceof Map ? root : (root       )?.items;
  if (!dict) throw new Error('state dict not found in data.pkl');
  for (const [k, v] of dict) {
    const c = v                                             ;
    if (typeof k !== 'string' || !c?.call || !/_rebuild_tensor(_v2)?$/.test(c.call.global ?? '')) continue;
    const a = tup(c.args );
    const pid = tup((a[0]                  ).persid);
    const stype = ((pid[1]                      ).global ?? '').split('.').pop() ;
    out.push({ name: k, dtype: STORAGE_DTYPE[stype] ?? stype, key: String(pid[2]), storageOffset: a[1]          , shape: tup(a[2])            , stride: tup(a[3])             });
  }
  return out;
}

                                                                                                                           

export async function parseTorchZip(src            , fileSize         )                     {
  const dir = await readZipDirectory(src, fileSize);
  const pkl = [...dir.values()].find((e) => e.name.endsWith('/data.pkl') || e.name === 'data.pkl');
  if (!pkl) throw new Error('no data.pkl in archive');
  if (pkl.method !== 0) throw new Error('compressed data.pkl not supported');
  const prefix = pkl.name.slice(0, -'data.pkl'.length);
  const raw = await src.read(await entryData(src, pkl), pkl.usize);
  const ts = tensorsFromState(unpickle(raw));
  const tensors = new Map                                           ();
  for (const t of ts) {
    const entry = dir.get(`${prefix}data/${t.key}`);
    if (entry && entry.method === 0) tensors.set(t.name, { ...t, entry });
  }
  return { src, tensors };
}

const EB                         = { BF16: 2, F16: 2, F32: 4 };

export async function readTorchRows(f           , name        , r0        , n        )                        {
  const t = f.tensors.get(name) ;
  const cols = t.shape[1];
  if (t.stride[1] !== 1 || t.stride[0] !== cols) throw new Error(`non-contiguous tensor ${name}`);
  const eb = EB[t.dtype];
  if (!eb) throw new Error(`unsupported dtype ${t.dtype}`);
  t.dataStart ??= await entryData(f.src, t.entry);
  const bytes = await f.src.read(t.dataStart + (t.storageOffset + r0 * cols) * eb, n * cols * eb);
  return t.dtype === 'BF16' ? decodeBF16(bytes, n * cols) : t.dtype === 'F16' ? decodeF16(bytes, n * cols) : decodeF32(bytes, n * cols);
}
