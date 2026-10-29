"""Idempotently patch upstream ecg-fm-benchmarking/code/main_lite_ecg.py to support `--finetune-dataset harm6_<ds>`.

Adds two branches (num_classes=6 / label encoding via src/harm6.py) and leaves everything else untouched,
so all upstream datasets behave exactly as in the paper.
Run: python src/patch_upstream.py /l/users/polina.kleidman/ecg-fm-ood/ecg-fm-benchmarking/code/main_lite_ecg.py
"""
import sys
from pathlib import Path

MARK = "# >>> harm6 patch"
SRC_DIR = str(Path(__file__).resolve().parent)

HEAD = f'''{MARK}
import sys as _sys
if "{SRC_DIR}" not in _sys.path: _sys.path.insert(0, "{SRC_DIR}")
import harm6 as _harm6
# <<< harm6 patch
'''

INIT_OLD = '        if(hparams.finetune_dataset == "ptb"):\n            num_classes = 18'
INIT_NEW = ('        if hparams.finetune_dataset.startswith("harm6_"):  ' + MARK + '\n'
            '            num_classes = len(_harm6.LABELS)\n'
            '            self.task = "classification_multi"\n'
            '        elif(hparams.finetune_dataset == "ptb"):\n            num_classes = 18')

SETUP_OLD = ('        if(self.hparams.finetune_dataset == "ptb"):\n'
             '            df_mapped["label"] = df_mapped["label"].apply(lambda x: multihot_encode(x, len(lbl_itos)))')
SETUP_NEW = ('        if self.hparams.finetune_dataset.startswith("harm6_"):  ' + MARK + '\n'
             '            lbl_itos = np.array(_harm6.LABELS)\n'
             '            df_mapped = _harm6.prepare(df_mapped, self.hparams.finetune_dataset[len("harm6_"):])\n'
             '            print("harm6 label counts:", _harm6.summary(df_mapped))\n'
             '        elif(self.hparams.finetune_dataset == "ptb"):\n'
             '            df_mapped["label"] = df_mapped["label"].apply(lambda x: multihot_encode(x, len(lbl_itos)))')


def main(path):
    p = Path(path)
    s = p.read_text()
    if MARK in s:
        print("already patched:", p); return
    assert INIT_OLD in s and SETUP_OLD in s, "upstream file changed; patch anchors not found"
    s = HEAD + s
    s = s.replace(INIT_OLD, INIT_NEW, 1).replace(SETUP_OLD, SETUP_NEW, 1)
    p.write_text(s)
    print("patched:", p)


if __name__ == "__main__":
    main(sys.argv[1])
