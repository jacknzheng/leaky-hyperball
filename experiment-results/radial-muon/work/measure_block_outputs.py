"""Run the seed-1 fixed- and learned-radius final checkpoints on the same validation text and
record how large each block's attention and MLP outputs are, plus how much the two models'
predictions differ. Usage: python work/measure_block_outputs.py <fineweb_val .bin> [sequences]"""
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

runs = Path(os.environ.get("RUNS", "outputs/muon-radial/runs"))
data, sequences = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 64
device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)

header = torch.from_file(str(data), False, 256, dtype=torch.int32)
assert header[0] == 20240520 and header[1] == 1
n = sequences * 1024
raw = data.read_bytes()[1024:1024 + 2 * (n + 1)]
tokens = torch.frombuffer(bytearray(raw), dtype=torch.uint16).long()
assert len(tokens) == n + 1, "data file has too few tokens"
inputs, targets = tokens[:-1].view(sequences, 1024), tokens[1:].view(sequences, 1024)

load = lambda p: {k: v.float().to(device) for k, v in torch.load(p, map_location="cpu", weights_only=True)["model"].items()}
models = {"fixed": load(runs / "s1-lr0.0275-postnorm-runpod/step-3250/common.pt"),
          "learned": load(runs / "s1-lr0.0275-hyperradius-runpod/step-3250/common.pt")}

freq = (1 / 1024) ** torch.linspace(0, 1, steps=128 // 4)
freq = torch.cat([freq, freq.new_zeros(128 // 4)])
theta = torch.outer(torch.arange(1024, dtype=torch.float32), freq)[None, :, None, :].to(device)
cos, sin = theta.cos(), theta.sin()

def rotary(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos + x2 * sin, -x1 * sin + x2 * cos), 3)

def forward(m, inp, stats):
    """Same computation as the trainer's GPT.forward, in float32, recording sums of squares."""
    lin = lambda x, name: F.linear(x, m[name + ".weight"], m[name + ".bias"])
    norm = lambda x, name: F.rms_norm(x, (768,), weight=m[name + ".gains"])
    B, T = inp.shape
    x = norm(m["embed.weight"][inp], "norm1")
    for b in range(12):
        p = f"blocks.{b}."
        stats["resid_attn"][b] += x.square().sum()
        h = norm(x, p + "norm1")
        q, k, v = (lin(h, p + "attn." + s).view(B, T, 6, 128) for s in "qkv")
        for s, t in zip("qkv", (q, k, v)):
            stats[s][b] += t.square().sum()
        q, k = rotary(F.rms_norm(q, (128,))), rotary(F.rms_norm(k, (128,)))
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=.12, is_causal=True)
        y = lin(y.transpose(1, 2).reshape(B, T, 768), p + "attn.proj")
        stats["attn"][b] += y.square().sum()
        x = x + y
        stats["resid_mlp"][b] += x.square().sum()
        y = lin(norm(x, p + "norm2"), p + "mlp.fc")
        stats["fc"][b] += y.square().sum()
        y = lin(y.relu().square(), p + "mlp.proj")
        stats["mlp"][b] += y.square().sum()
        x = x + y
    stats["resid_final"] += x.square().sum()
    logits = lin(norm(x, "norm2"), "proj")
    return 15 * logits * (logits.square() + 15 ** 2).rsqrt()

stats = {k: {s: torch.zeros(12, device=device) for s in ("q", "k", "v", "attn", "fc", "mlp", "resid_attn", "resid_mlp")} for k in models}
for k in stats:
    stats[k]["resid_final"] = torch.zeros((), device=device)
loss = {k: torch.zeros((), device=device) for k in models}
kl, agree = torch.zeros((), device=device), torch.zeros((), device=device)
with torch.no_grad():
    for i in range(0, sequences, 4):
        inp, tgt = inputs[i:i + 4].to(device), targets[i:i + 4].to(device)
        logp = {}
        for k, m in models.items():
            logits = forward(m, inp, stats[k]).view(-1, 50304)
            loss[k] += F.cross_entropy(logits, tgt.view(-1), reduction="sum")
            logp[k] = logits.log_softmax(-1)
        kl += (logp["fixed"].exp() * (logp["fixed"] - logp["learned"])).sum()
        agree += (logp["fixed"].argmax(-1) == logp["learned"].argmax(-1)).sum()
        print(f"{i + 4}/{sequences} sequences", flush=True)

count = n * 768
rms = {k: {s: (v / (count * (4 if s == "fc" else 1))).sqrt().tolist() for s, v in st.items() if s != "resid_final"} | {"resid_final": (st["resid_final"] / count).sqrt().item()}
       for k, st in stats.items()}
result = dict(tokens=n, data=data.name, device=device,
              loss={k: (v / n).item() for k, v in loss.items()},
              kl_fixed_to_learned=(kl / n).item(), top1_agreement=(agree / n).item(), rms=rms)
out = Path("outputs/muon-radial/block-outputs-real-text-seed1.json")
out.write_text(json.dumps(result, indent=1))
print(json.dumps({k: v for k, v in result.items() if k != "rms"}, indent=1))
for s in ("attn", "mlp"):
    print(s, "learned/fixed:", " ".join(f"{l / f:.2f}" for l, f in zip(rms["learned"][s], rms["fixed"][s])))
print("residual before attn, learned/fixed:", " ".join(f"{l / f:.2f}" for l, f in zip(rms["learned"]["resid_attn"], rms["fixed"]["resid_attn"])))
