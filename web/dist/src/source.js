// Random-access byte sources: HTTP range requests (Node and browser) and local files (Node).

                             
                      
                                                                          
                                                         
                                                                                   
                    
 

                              
                   
                           
                                   
 

export class HttpError extends Error {
  status        ;
  constructor(status        , url        ) {
    super(`HTTP ${status} for ${url}`);
    this.status = status;
  }
}

const sleep = (ms        ) => new Promise((r) => setTimeout(r, ms));

export class HttpSource                       {
           id        ;
  bytesRead = 0;
          url        ;
  /** Final URL after redirects (e.g. the signed CDN URL behind huggingface.co/.../resolve/...).
   *  Reusing it means one rate-limited resolve per file instead of one per range read. */
          resolved         ;
          opts             ;
  constructor(url        , opts              = {}) {
    this.url = url;
    this.id = url;
    this.opts = opts;
  }
  async read(offset        , len        )                      {
    if (len <= 0) return new Uint8Array(0);
    const f = this.opts.fetchImpl ?? fetch;
    const retries = this.opts.retries ?? 4;
    let lastErr         ;
    for (let attempt = 0; attempt <= retries; attempt++) {
      try {
        const target = this.resolved ?? this.url;
        const res = await f(target, {
          headers: { ...(this.resolved ? {} : this.opts.headers ?? {}), Range: `bytes=${offset}-${offset + len - 1}` },
        });
        if (this.resolved && (res.status === 403 || res.status === 410)) { this.resolved = undefined; continue; } // signed URL expired
        if (res.status === 416) return new Uint8Array(0);
        if (res.status === 429) {
          const wait = Math.min(Number(res.headers.get('retry-after') ?? 30), 150);
          await sleep(wait * 1000);
          throw new HttpError(429, this.url);
        }
        if (!this.resolved && res.url && res.url !== this.url && (res.status === 206 || res.status === 200)) this.resolved = res.url;
        if (res.status !== 206 && res.status !== 200) {
          // 429/5xx are worth retrying; 4xx are not.
          if (res.status === 429 || res.status >= 500) throw new HttpError(res.status, this.url);
          throw Object.assign(new HttpError(res.status, this.url), { fatal: true });
        }
        let buf = new Uint8Array(await res.arrayBuffer());
        if (res.status === 200) buf = buf.subarray(offset, offset + len); // server ignored Range
        this.bytesRead += buf.length;
        return buf;
      } catch (e) {
        lastErr = e;
        if ((e                       ).fatal) throw e;
        await sleep(500 * 2 ** attempt + Math.random() * 250);
      }
    }
    throw lastErr;
  }
}

/** In-memory source, used by tests and for already-downloaded buffers. */
export class BufferSource                       {
           id        ;
  bytesRead = 0;
          buf            ;
  constructor(buf            , id = 'buffer') {
    this.buf = buf;
    this.id = id;
  }
  async read(offset        , len        )                      {
    const out = this.buf.slice(offset, offset + len);
    this.bytesRead += out.length;
    return out;
  }
}

const OPEN_FILES = new Set         ();

/** Local file source (Node only; imported lazily so the browser bundle never touches node:fs). */
export async function fileSource(path        )                      {
  const fs = await import('node:fs/promises');
  const fh = await fs.open(path, 'r');
  OPEN_FILES.add(fh); // keep a strong reference; handles are closed at process exit
  const src             = {
    id: path,
    bytesRead: 0,
    async read(offset        , len        ) {
      const out = new Uint8Array(len);
      const { bytesRead } = await fh.read(out, 0, len, offset);
      src.bytesRead += bytesRead;
      return out.subarray(0, bytesRead);
    },
  };
  return src;
}

/** Sequential little-endian reader over a ByteSource that fetches in growing chunks. */
export class SeqReader {
          src            ;
          buf = new Uint8Array(0);
          bufStart = 0;
  pos        ;
          chunk        ;
  constructor(src            , pos = 0, chunk = 1 << 18) {
    this.src = src;
    this.pos = pos;
    this.chunk = chunk;
  }
          async ensure(n        )                {
    const have = this.bufStart + this.buf.length - this.pos;
    if (this.pos >= this.bufStart && have >= n) return;
    const want = Math.max(n, this.chunk);
    const fresh = await this.src.read(this.pos, want);
    if (fresh.length < n) throw new Error(`unexpected end of file at ${this.pos} (wanted ${n})`);
    this.buf = fresh;
    this.bufStart = this.pos;
    this.chunk = Math.min(this.chunk * 2, 1 << 23);
  }
  async bytes(n        )                      {
    await this.ensure(n);
    const o = this.pos - this.bufStart;
    this.pos += n;
    return this.buf.subarray(o, o + n);
  }
  async skip(n        )                {
    const end = this.bufStart + this.buf.length;
    if (this.pos + n <= end) this.pos += n;
    else this.pos += n; // next ensure() refetches from the new position
  }
          async dv(n        )                    {
    const b = await this.bytes(n);
    return new DataView(b.buffer, b.byteOffset, n);
  }
  async u8() { return (await this.dv(1)).getUint8(0); }
  async i8() { return (await this.dv(1)).getInt8(0); }
  async u16() { return (await this.dv(2)).getUint16(0, true); }
  async i16() { return (await this.dv(2)).getInt16(0, true); }
  async u32() { return (await this.dv(4)).getUint32(0, true); }
  async i32() { return (await this.dv(4)).getInt32(0, true); }
  async f32() { return (await this.dv(4)).getFloat32(0, true); }
  async f64() { return (await this.dv(8)).getFloat64(0, true); }
  async u64() { return Number((await this.dv(8)).getBigUint64(0, true)); }
  async i64() { return Number((await this.dv(8)).getBigInt64(0, true)); }
  async str()                  {
    const n = await this.u64();
    if (n > 1 << 26) throw new Error(`implausible string length ${n}`);
    return new TextDecoder().decode(await this.bytes(n));
  }
}

/** Browser File/Blob source: range reads via Blob.slice, nothing is uploaded anywhere. */
export class BlobSource                       {
           id        ;
  bytesRead = 0;
          blob      ;
  constructor(blob      , id = 'local file') {
    this.blob = blob;
    this.id = id;
  }
  async read(offset        , len        )                      {
    const out = new Uint8Array(await this.blob.slice(offset, offset + len).arrayBuffer());
    this.bytesRead += out.length;
    return out;
  }
}
