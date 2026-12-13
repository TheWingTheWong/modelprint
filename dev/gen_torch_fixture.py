"""Tiny torch.save fixture for test/torchzip.test.ts (dev only; needs torch)."""
import json, collections, torch, sys
torch.manual_seed(0)
sd = collections.OrderedDict()
sd['model.layers.0.mlp.down_proj.weight'] = torch.randn(4, 8).to(torch.bfloat16)
sd['model.layers.0.self_attn.o_proj.weight'] = torch.randn(8, 8).to(torch.float16)
sd['model.layers.1.mlp.down_proj.weight'] = torch.randn(4, 8)
big = torch.randn(10, 8)
sd['model.layers.1.self_attn.o_proj.weight'] = big[2:10]  # view with a storage offset
torch.save(sd, sys.argv[1])
json.dump({k: v.float().flatten().tolist() for k, v in sd.items()}, open(sys.argv[2], 'w'))
