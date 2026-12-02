"""CPU smoke test of the ECG-FM wrapper in ~/fmenv: build the model from the checkpoint, check that the pretrained
weights really ended up in the encoder, run a forward pass and print the learning-rate groups.
  PYTHONPATH=src:ecg-fm-benchmarking/code ~/fmenv/bin/python src/smoke_ecgfm.py
"""
import sys
import torch

ROOT = "/home/polina.kleidman/ecg-fm-ood"
sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/ecg-fm-benchmarking/code"]
from ecg_fm_wrapper import ECG_FM_Wrapper  # noqa: E402

CK = f"{ROOT}/checkpoints/ecg_fm/mimic_iv_ecg_physionet_pretrained.pt"
m = ECG_FM_Wrapper(num_classes=6, num_output_tokens=2500, pretrained_path=CK, eval_mode="finetuning_linear")
msd = m.model.state_dict()
print("wrapper encoder tensors", len(msd), "params", sum(v.numel() for v in msd.values()))

ck = torch.load(CK, map_location="cpu", weights_only=False)
sd = ck["model"]
# checkpoint keys are those of the pretraining model; in the fine-tuning model they sit under "encoder."
# the positional conv uses weight norm: old-style weight_g / weight_v vs parametrizations.weight.original0 / original1
def target(k):
    for cand in ("encoder." + k,
                 "encoder." + k.replace("weight_g", "parametrizations.weight.original0").replace("weight_v", "parametrizations.weight.original1"),
                 k):
        if cand in msd:
            return cand
    return None

same, diff, absent, used = [], [], [], set()
for k, v in sd.items():
    t = target(k)
    if t is None:
        absent.append(k)
    elif msd[t].shape == v.shape and torch.equal(msd[t].cpu(), v.cpu()):
        same.append(k); used.add(t)
    else:
        diff.append((k, t, tuple(v.shape), tuple(msd[t].shape))); used.add(t)
print(f"checkpoint tensors {len(sd)}: identical in model {len(same)}, different {len(diff)}, not in model {len(absent)}")
print("different:", diff)
print("checkpoint-only (pretraining heads expected):", absent)
print("model tensors without a checkpoint counterpart:", [k for k in msd if k not in used])
print("conv_pos keys in model:", [k for k in msd if "conv_pos" in k])
ok = not diff and all(any(x in k for x in ("mask_emb", "quantizer", "project_q", "final_proj")) for k in absent) and not [k for k in msd if k not in used]
print("WEIGHTS_OK" if ok else "WEIGHTS_MISMATCH")

m.eval()
with torch.no_grad():
    for n in (2500, 1250):
        y = m(torch.randn(2, 12, n) * 0.2)
        print("input", (2, 12, n), "-> output", tuple(y.shape), "finite", bool(torch.isfinite(y).all()))
print("lr groups (parameters):", [sum(p.numel() for p in g["params"]) for g in m.get_params()])
print("SMOKE_OK")
