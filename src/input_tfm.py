"""Evaluation-time input alignment (ablation of the device shift, 2026-12-02).

CODE-15% / SaMi-Trop / CODE-test tracings have 2-3x the per-lead standard deviation of PTB-XL / SPH / Chapman and a
non-zero baseline, and the benchmark feeds raw amplitudes to the models (`--normalize False`). These transforms change
only the *input scale* of the evaluated dataset, never the weights, so they separate "the model sees out-of-range
amplitudes" from "the ECGs / labels are different". None of them uses target labels.

Selected with the environment variable INPUT_TFM (set by cluster/eval_bench.sh from an `@<spec>` suffix of the
evaluation dataset, e.g. `harm6_code15@match`); several operations can be chained with `+`:
  center  subtract the per-crop, per-lead mean (removes the baseline offset only)
  gain    multiply by one scalar g = median over leads of std_source / std_target (pure unit / gain correction)
  match   per-lead affine map of the target dataset statistics onto the source ones:
          x' = (x - mean_tgt) / std_tgt * std_src + mean_src   (dataset-level, unlabeled target statistics)
  zs      per-crop, per-lead z-score, rescaled to the source per-lead std (instance-level gain normalisation)
  x<f>    multiply by the constant f, e.g. `x0.1` (explicit unit conversion)
`mean_*` / `std_*` are the upstream dataset statistics (mean.npy / std.npy in the preprocessed folder).
Inserted into the upstream transform list by src/patch_upstream.py (after Resample, before ToTensor).
"""
from pathlib import Path

import numpy as np

OPS = {"center", "gain", "match", "zs"}


class InputTfm:
    def __init__(self, spec, tgt_mean, tgt_std, src_dir=None):
        self.ops = [o for o in spec.split("+") if o]
        assert all(o in OPS or self._const(o) is not None for o in self.ops), f"unknown INPUT_TFM op in {spec!r}; known: {sorted(OPS)} or x<float>"
        self.tm = np.asarray(tgt_mean, dtype=np.float32).reshape(1, -1)
        self.ts = np.asarray(tgt_std, dtype=np.float32).reshape(1, -1) + 1e-8
        self.sm = self.ss = None
        if src_dir:
            self.sm = np.load(Path(src_dir) / "mean.npy").astype(np.float32).reshape(1, -1)
            self.ss = np.load(Path(src_dir) / "std.npy").astype(np.float32).reshape(1, -1)
        if any(o in ("gain", "match", "zs") for o in self.ops):
            assert self.ss is not None, "INPUT_TFM_SRC (preprocessed folder of the training dataset) is required"
        self.g = float(np.median(self.ss / self.ts)) if self.ss is not None else float("nan")
        print(f"InputTfm {self.ops}: target std {np.round(self.ts.ravel(), 3).tolist()}"
              + (f", source std {np.round(self.ss.ravel(), 3).tolist()}, scalar gain {self.g:.3f}" if self.ss is not None else ""), flush=True)

    @staticmethod
    def _const(op):
        try:
            return float(op[1:]) if op.startswith("x") else None
        except ValueError:
            return None

    def __call__(self, sample):
        data, label, static, static_cat, idxs = sample
        x = np.asarray(data, dtype=np.float32)  # (time, leads)
        for op in self.ops:
            if op == "center":
                x = x - x.mean(axis=0, keepdims=True)
            elif op == "gain":
                x = x * self.g
            elif op == "match":
                x = (x - self.tm) / self.ts * self.ss + self.sm
            elif op == "zs":
                x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6) * self.ss
            else:
                x = x * self._const(op)
        return (np.ascontiguousarray(x, dtype=np.float32), label, static, static_cat, idxs)
