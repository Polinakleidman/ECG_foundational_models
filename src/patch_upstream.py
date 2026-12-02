"""Idempotently patch upstream ecg-fm-benchmarking/code/main_lite_ecg.py so that `--finetune-dataset` accepts the
extra tasks registered in src/tasks.py (harm6_<ds>, chagas_*, acs_chongqing).

Adds two branches and leaves everything else untouched, so all upstream datasets behave exactly as in the paper.
Run: python src/patch_upstream.py /l/users/polina.kleidman/ecg-fm-ood/ecg-fm-benchmarking/code/main_lite_ecg.py
Re-running replaces an older version of the patch (built from the git HEAD content, written atomically).
"""
import subprocess
import sys
from pathlib import Path

MARK = "# >>> extra-tasks patch"
SRC_DIR = str(Path(__file__).resolve().parent)

HEAD = f'''{MARK}
import sys as _sys
if "{SRC_DIR}" not in _sys.path: _sys.path.insert(0, "{SRC_DIR}")
import tasks as _tasks
# <<< extra-tasks patch
'''

INIT_OLD = '        if(hparams.finetune_dataset == "ptb"):\n            num_classes = 18'
INIT_NEW = ('        if _tasks.resolve(hparams.finetune_dataset) is not None:  ' + MARK + '\n'
            '            num_classes = _tasks.resolve(hparams.finetune_dataset)[0]\n'
            '            self.task = "classification_multi"\n'
            '        elif(hparams.finetune_dataset == "ptb"):\n            num_classes = 18')

SETUP_OLD = ('        if(self.hparams.finetune_dataset == "ptb"):\n'
             '            df_mapped["label"] = df_mapped["label"].apply(lambda x: multihot_encode(x, len(lbl_itos)))')
SETUP_NEW = ('        if _tasks.resolve(self.hparams.finetune_dataset) is not None:  ' + MARK + '\n'
             '            _, _lbls, _prep = _tasks.resolve(self.hparams.finetune_dataset)\n'
             '            lbl_itos = np.array(_lbls)\n'
             '            df_mapped = _prep(df_mapped)\n'
             '            print("extra task", self.hparams.finetune_dataset, _tasks.summary(df_mapped))\n'
             '        elif(self.hparams.finetune_dataset == "ptb"):\n'
             '            df_mapped["label"] = df_mapped["label"].apply(lambda x: multihot_encode(x, len(lbl_itos)))')


S4_OLD = 'def cauchy_conj(v, z, w):\n    """ Pykeops version """'
S4_NEW = '''def cauchy_conj_naive(v, z, w):  # >>> extra-tasks patch
    """Pure-torch equivalent of the pykeops cauchy_conj: sum_j v_j/(z-w_j) + conj(v_j)/(z-conj(w_j)).
    Used when S4_CAUCHY=naive (pykeops JIT cannot link on the cluster). Sizes here are tiny (N=8, L<=600)."""
    v, z, w = _broadcast_dims(v, z, w)
    v2, w2 = _conj(v), _conj(w)
    return (v2.unsqueeze(-1) / (z.unsqueeze(-2) - w2.unsqueeze(-1))).sum(dim=-2)


def cauchy_conj(v, z, w):
    import os
    if os.environ.get("S4_CAUCHY", "") == "naive":
        return cauchy_conj_naive(v, z, w)
    return cauchy_conj_keops(v, z, w)


def cauchy_conj_keops(v, z, w):
    """ Pykeops version """'''

# Upstream bug (found 2026-11-05): the cpsc2018 branch of setup_dataset indexes a "labels" column that
# prepare_data_cpsc2018 never creates and passes the lbl_itos dict itself to multihot_encode, so every CPSC2018
# fine-tuning run crashes with KeyError: 'labels'. We give it the same label handling as the georgia / cpsc_extra
# branches (label_filtered, 9 classes), which is what the paper's 9-class CPSC2018 task must have used.
CPSC_OLD = ('        elif(self.hparams.finetune_dataset == "cpsc2018"):\n'
            '            df_mapped = df_mapped[df_mapped["data_length"] >= 5000]\n'
            '            df_mapped["label"] = df_mapped["labels"].apply(lambda x: multihot_encode(x, len(lbl_itos)))\n')
CPSC_NEW = ('        elif(self.hparams.finetune_dataset == "cpsc2018"):  # >>> cpsc2018 fix: upstream refers to a non-existent "labels" column\n'
            '            df_mapped = df_mapped[df_mapped["data_length"] >= 5000]\n'
            '            lbl_itos = np.array(lbl_itos["label_filtered"])\n'
            '            df_mapped["label"] = df_mapped["label_filtered_numeric"].apply(lambda x: multihot_encode(x, len(lbl_itos)))\n')

# Upstream bug (found 2026-11-06): the ningbo branch of __init__ hardcodes num_classes = 68, but prepare_data_ningbo
# with its default min_cnt=10 yields 66 filtered labels on the PhysioNet 2021 Ningbo release, so every run crashes in
# the loss ("Target size [64, 66] must be the same as input size [64, 68]"). Take the class count from lbl_itos instead.
NINGBO_OLD = ('        elif(hparams.finetune_dataset == "ningbo"):\n'
              '            num_classes = 68\n')
NINGBO_NEW = ('        elif(hparams.finetune_dataset == "ningbo"):  # >>> ningbo fix: class count from lbl_itos (upstream hardcodes 68)\n'
              '            import pickle as _pk; from pathlib import Path as _P\n'
              '            num_classes = len(_pk.load(open(_P(hparams.data.split(",")[0]) / "lbl_itos.pkl", "rb"))["label_filtered"])\n')


# Test-only datasets (found 2026-11-12): SaMi-Trop has a single strat_fold, so the upstream split leaves df_train empty
# and TimeSeriesDataset crashes on df.iloc[0]. In eval-only mode the train/val loaders are never iterated, so we hand
# them the test frame. Training runs are unaffected (condition requires eval_only).
BASE_OLD = ('            df_test = df_mapped[df_mapped.strat_fold==max_fold_id]\n'
            '            dataset_config_train = TimeSeriesDatasetConfig(')
BASE_NEW = ('            df_test = df_mapped[df_mapped.strat_fold==max_fold_id]\n'
            '            if getattr(self.hparams, "eval_only", "") != "" and len(df_train) == 0:  # >>> test-only dataset fix (SaMi-Trop)\n'
            '                df_train, df_val = df_test, df_test\n'
            '            dataset_config_train = TimeSeriesDatasetConfig(')


# Input-alignment ablation (2026-12-02): env INPUT_TFM adds src/input_tfm.InputTfm to the transform list of the loaded
# dataset (after Resample, before the model transforms). `mean`/`std` are the statistics of that dataset; the source
# statistics come from INPUT_TFM_SRC. Unset -> the pipeline is byte-identical to upstream.
TFM_OLD = ('            if self.hparams.normalize:\n'
           '                tfms_lst.append(Normalize(self.ds_mean, self.ds_std))\n'
           "            if hasattr(self.model, 'get_model_transforms'):")
TFM_NEW = ('            if __import__("os").environ.get("INPUT_TFM", ""):  # >>> input-alignment ablation (src/input_tfm.py)\n'
           '                import input_tfm as _itf\n'
           '                _env = __import__("os").environ\n'
           '                tfms_lst.append(_itf.InputTfm(_env["INPUT_TFM"], mean, std, _env.get("INPUT_TFM_SRC")))\n'
           + TFM_OLD)


# ECG-FM (2026-12-02): upstream has no `ecg_fm` architecture branch (its wrapper is commented out). The branch imports
# src/ecg_fm_wrapper.py lazily, so fairseq-signals is only needed in the ECG-FM environment (~/fmenv).
FM_OLD = ('        elif(hparams.architecture=="st_mem"):\n'
          '            self.model = StMemWrapper(')
FM_NEW = ('        elif(hparams.architecture=="ecg_fm"):  # >>> ECG-FM branch (src/ecg_fm_wrapper.py)\n'
          '            from ecg_fm_wrapper import ECG_FM_Wrapper\n'
          '            self.model = ECG_FM_Wrapper(num_classes=num_classes, num_output_tokens=input_size_model,\n'
          '                                        pretrained_path=hparams.pretrained, eval_mode=hparams.eval_mode, lr=self.lr,\n'
          '                                        discriminative_lr_factor=hparams.discriminative_lr_factor)\n'
          + FM_OLD)


def pristine(code_dir: Path, rel: str) -> str:
    """Upstream content of a tracked file (git HEAD), without touching the working tree."""
    top = subprocess.run(["git", "-C", str(code_dir), "rev-parse", "--show-prefix"], check=True, capture_output=True, text=True).stdout.strip()
    return subprocess.run(["git", "-C", str(code_dir), "show", f"HEAD:{top}{rel}"], check=True, capture_output=True, text=True).stdout


def atomic_write(p: Path, s: str):
    """Replace the file in one rename, so a job that starts while we patch never sees a pristine or half-written file."""
    tmp = p.with_name(p.name + ".patching")
    tmp.write_text(s)
    tmp.replace(p)


def patch_base(code_dir: Path):
    p = code_dir / "main_lite_base.py"
    s = pristine(code_dir, "main_lite_base.py")
    assert BASE_OLD in s, "main_lite_base anchor not found"
    assert TFM_OLD in s, "main_lite_base transform anchor not found"
    atomic_write(p, s.replace(BASE_OLD, BASE_NEW, 1).replace(TFM_OLD, TFM_NEW, 1))
    print("patched:", p)


def patch_s4(code_dir: Path):
    # two copies of the S4 module: models/s42.py (S4 baseline) and ts/s4_modules/s42.py (ECG-CPC predictor)
    for rel in ("clinical_ts/models/s42.py", "clinical_ts/ts/s4_modules/s42.py"):
        p = code_dir / rel
        s = pristine(code_dir, rel)
        assert S4_OLD in s, f"{rel}: anchor not found"
        atomic_write(p, s.replace(S4_OLD, S4_NEW, 1))
        print("patched:", p)


def patch_py39(code_dir: Path):
    """`int | float` in the BaseConfig dataclass (PEP 604) is evaluated when the class body runs, which fails under the
    Python 3.9 of the ECG-FM environment. typing.Union is equivalent and works in both environments."""
    rel = "clinical_ts/template_modules.py"
    s = pristine(code_dir, rel)
    n = s.count("int | float")
    assert n > 0, "template_modules.py: PEP 604 anchor not found"
    s = "from typing import Union as _Union  # >>> Python 3.9 compatibility (src/patch_upstream.py)\n" + s.replace("int | float", "_Union[int, float]")
    atomic_write(code_dir / rel, s)
    print(f"patched: {code_dir / rel} ({n} unions)")


def main(path):
    p = Path(path)
    patch_s4(p.parent)
    patch_base(p.parent)
    patch_py39(p.parent)
    s = pristine(p.parent, p.name)  # pristine upstream
    assert INIT_OLD in s and SETUP_OLD in s, "upstream file changed; patch anchors not found"
    s = HEAD + s
    s = s.replace(INIT_OLD, INIT_NEW, 1).replace(SETUP_OLD, SETUP_NEW, 1)
    assert CPSC_OLD in s, "cpsc2018 anchor not found"
    s = s.replace(CPSC_OLD, CPSC_NEW, 1)
    assert NINGBO_OLD in s, "ningbo anchor not found"
    s = s.replace(NINGBO_OLD, NINGBO_NEW, 1)
    assert FM_OLD in s, "ecg_fm anchor not found"
    s = s.replace(FM_OLD, FM_NEW, 1)
    atomic_write(p, s)
    print("patched:", p)


if __name__ == "__main__":
    main(sys.argv[1])
