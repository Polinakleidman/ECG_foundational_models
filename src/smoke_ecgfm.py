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
same = diff = absent = 0
bad = []
for k, v in sd.items():
    cand = [kk for kk in msd if kk == k or kk.endswith("." + k)]
    if not cand:
        absent += 1
        continue
    w = msd[cand[0]]
    if w.shape == v.shape and torch.equal(w.cpu(), v.cpu()):
        same += 1
    else:
        diff += 1
        bad.append(k)
print(f"checkpoint tensors {len(sd)}: identical in model {same}, different {diff}, not in model {absent}")
print("different:", bad[:10])
print("not in model (first 10):", [k for k in sd if not any(kk == k or kk.endswith('.' + k) for kk in msd)][:10])

m.eval()
with torch.no_grad():
    for n in (2500, 1250):
        y = m(torch.randn(2, 12, n) * 0.2)
        print("input", (2, 12, n), "-> output", tuple(y.shape), "finite", bool(torch.isfinite(y).all()))
print("lr groups (parameters):", [sum(p.numel() for p in g["params"]) for g in m.get_params()])
print("SMOKE_OK")
