"""Idempotently patch upstream ecg-fm-benchmarking/code/main_lite_ecg.py so that `--finetune-dataset` accepts the
extra tasks registered in src/tasks.py (harm6_<ds>, chagas_*, acs_chongqing).

Adds two branches and leaves everything else untouched, so all upstream datasets behave exactly as in the paper.
Run: python src/patch_upstream.py /l/users/polina.kleidman/ecg-fm-ood/ecg-fm-benchmarking/code/main_lite_ecg.py
Re-running replaces an older version of the patch (the file is restored from git first).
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


def main(path):
    p = Path(path)
    subprocess.run(["git", "-C", str(p.parent), "checkout", "--", p.name], check=True)  # restore pristine upstream
    s = p.read_text()
    assert INIT_OLD in s and SETUP_OLD in s, "upstream file changed; patch anchors not found"
    s = HEAD + s
    s = s.replace(INIT_OLD, INIT_NEW, 1).replace(SETUP_OLD, SETUP_NEW, 1)
    p.write_text(s)
    print("patched:", p)


if __name__ == "__main__":
    main(sys.argv[1])
