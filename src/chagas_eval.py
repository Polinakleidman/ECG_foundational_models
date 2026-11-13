"""Chagas task evaluation (PhysioNet Challenge 2025 style, without MIMIC):
  model trained on chagas_code15 (weak self-reported labels) ->
  - AUROC / AUPRC on the CODE-15% test fold (weak labels)
  - sensitivity on SaMi-Trop (all serologically confirmed positives)
  - specificity on PTB-XL (assumed negatives, German population)
  - AUROC on the pooled SaMi-Trop + PTB-XL set (the Challenge's "strong-label" style evaluation)
Operating point: threshold at 90 % specificity on the CODE-15% *validation*-free proxy = PTB-XL negatives
(reported) AND the threshold giving 90 % specificity on CODE-15% test negatives (transfer check).

python src/chagas_eval.py MODEL [MODE] [SEED] [TRAIN_TASK=chagas_code15]   -> prints a json summary, writes outputs/chagas_<model>_s<seed>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path("/home/polina.kleidman/ecg-fm-ood")
sys.path.insert(0, str(ROOT / "src"))
from analysis import load_run, sens_spec, threshold_at_specificity, bootstrap_ci, ece  # noqa: E402


def main(model, mode="finetuning_linear", seed="0", train="chagas_code15"):
    src = ROOT / "outputs" / mode / f"{model}_{train}_s{seed}"
    p_code, y_code, _ = load_run(src)
    p_code, y_code = p_code[:, 0], y_code[:, 0]
    xd = ROOT / "outputs" / "xdomain" / mode
    p_sami, _, _ = load_run(xd / f"{model}_{train}__chagas_samitrop_s{seed}")
    p_ptb, _, _ = load_run(xd / f"{model}_{train}__chagas_ptbxl_s{seed}")
    p_sami, p_ptb = p_sami[:, 0], p_ptb[:, 0]
    pooled_p = np.concatenate([p_sami, p_ptb]); pooled_y = np.concatenate([np.ones(len(p_sami)), np.zeros(len(p_ptb))])
    out = {"model": model, "mode": mode, "seed": seed, "train": train,
           "code15_test": {"n": int(len(y_code)), "pos": int(y_code.sum()),
                           "auroc": float(roc_auc_score(y_code, p_code)),
                           "auroc_ci": bootstrap_ci(lambda a, b: roc_auc_score(a, b), y_code[:, None], p_code[:, None], 200),
                           "auprc": float(average_precision_score(y_code, p_code)), "ece": ece(y_code, p_code)},
           "samitrop_n": int(len(p_sami)), "ptbxl_n": int(len(p_ptb)),
           "pooled_samitrop_ptbxl_auroc": float(roc_auc_score(pooled_y, pooled_p)),
           "pooled_auprc": float(average_precision_score(pooled_y, pooled_p))}
    for name, thr in [("thr_spec90_ptbxl", threshold_at_specificity(np.zeros(len(p_ptb)), p_ptb, 0.9)),
                      ("thr_spec90_code15", threshold_at_specificity(y_code, p_code, 0.9)),
                      ("thr_0.5", 0.5)]:
        sens_s = sens_spec(np.ones(len(p_sami)), p_sami, thr)[0]
        spec_p = sens_spec(np.zeros(len(p_ptb)), p_ptb, thr)[1]
        sens_c, spec_c = sens_spec(y_code, p_code, thr)
        out[name] = {"threshold": float(thr), "sens_samitrop": sens_s, "spec_ptbxl": spec_p,
                     "sens_code15": sens_c, "spec_code15": spec_c}
    out["score_dist"] = {k: {"median": float(np.median(v)), "p90": float(np.quantile(v, .9))}
                         for k, v in [("samitrop", p_sami), ("ptbxl", p_ptb), ("code15_pos", p_code[y_code == 1]), ("code15_neg", p_code[y_code == 0])]}
    (ROOT / "outputs" / f"chagas_{model}_s{seed}{'' if train == 'chagas_code15' else '_' + train[len('chagas_code15'):]}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
