"""Generate dequantization fixtures with gguf-py's reference numpy dequantizer.

Dev-only (CI uses the committed fixtures): uv run --with gguf --with numpy dev/gen_quant_fixtures.py
Writes test/fixtures/quant.bin: per type: u32 type, u32 n_elements, u32 n_bytes, raw bytes, f32 expected.
"""
import struct, sys
import numpy as np
from gguf import quants, GGMLQuantizationType as Q

F16_FIELDS = {
    Q.Q8_0: [0], Q.Q4_0: [0], Q.Q4_1: [0, 2], Q.Q5_0: [0], Q.Q5_1: [0, 2],
    Q.IQ4_NL: [0], Q.IQ4_XS: [0], Q.Q2_K: [80, 82], Q.Q3_K: [108],
    Q.Q4_K: [0, 2], Q.Q5_K: [0, 2], Q.Q6_K: [208],
    Q.IQ2_XXS: [0], Q.IQ2_XS: [0], Q.IQ2_S: [0], Q.IQ3_XXS: [0], Q.IQ3_S: [0], Q.IQ1_S: [0], Q.IQ1_M: [],
}
rng = np.random.default_rng(20261213)
out = bytearray()
for qt, fields in F16_FIELDS.items():
    bs, tb = quants.GGML_QUANT_SIZES[qt]
    nblocks = 2048 // bs if bs > 1 else 2048
    nblocks = max(nblocks, 8)
    raw = rng.integers(0, 256, size=(nblocks, tb), dtype=np.uint8)
    for f in fields:
        v = (rng.uniform(1e-3, 1e-1, nblocks) * rng.choice([-1, 1], nblocks)).astype(np.float16)
        raw[:, f:f + 2] = v.view(np.uint8).reshape(nblocks, 2)
    exp = quants.dequantize(raw.reshape(-1), qt).astype(np.float32).reshape(-1)
    n = nblocks * bs
    assert exp.size == n, (qt, exp.size, n)
    out += struct.pack('<III', int(qt), n, raw.size) + raw.tobytes() + exp.tobytes()
    print(qt.name, n, 'elements')
open(sys.argv[1] if len(sys.argv) > 1 else 'test/fixtures/quant.bin', 'wb').write(out)
