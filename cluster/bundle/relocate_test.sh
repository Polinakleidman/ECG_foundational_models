#!/bin/bash
# Scenario test of remote/relocate.sh on a tiny fake tree (GNU tools; run on the login node).
set -u
W=/tmp/pk_bundle/rtest; rm -rf $W; mkdir -p $W; R=/tmp/pk_bundle/in/remote/relocate.sh
mk() {  # mk DIR SRC_HOME : a pristine tree as the archive ships it
  local d=$1 s=$2; mkdir -p $d/remote $d/cluster $d/src $d/ecg-fm-benchmarking/code/clinical_ts/models/conf/data $d/checkpoints/cpc $d/envs/main/bin $d/envs/fm/bin $d/envs/py312/bin
  cp $R $d/remote/
  printf 'ROOT=%s/ecg-fm-ood\nsource %s/myenv/bin/activate\nexport PATH=%s/fmenv/bin:$PATH\nB=%s/pykeops_build\n' $s $s $s $s > $d/cluster/run_bench.sh
  cp $d/cluster/run_bench.sh $d/cluster/eval_bench.sh
  printf 'LABELS = Path("%s/ecg-fm-ood/data/labels")\n' $s > $d/src/tasks.py
  printf 'import sys\nsys.path.insert(0, "%s/ecg-fm-ood/src")\n' $s > $d/ecg-fm-benchmarking/code/main_lite_ecg.py
  printf 'path: "%s/ecg-fm-ood/data/proc/ptb-xl/records500"\n' $s > $d/ecg-fm-benchmarking/code/clinical_ts/models/conf/data/ecg_ptbxl.yaml
  printf 'pretrained: "%s/ecg-fm-ood/checkpoints/cpc/last_11597276.ckpt"\n' $s > $d/checkpoints/cpc/config_last_11597276_ckpt.yaml
  printf 'home = /usr/bin\nexecutable = /usr/bin/python3.12\ncommand = /usr/bin/python3 -m venv %s/myenv\n' $s > $d/envs/main/pyvenv.cfg
  printf '#!%s/myenv/bin/python3\n' $s > $d/envs/main/bin/pip; printf '#!%s/fmenv/bin/python\n' $s > $d/envs/fm/bin/pip
  printf '#!/bin/sh\n' > $d/envs/py312/bin/python3.12; chmod +x $d/envs/py312/bin/python3.12
}
sig() { (cd $1 && cat cluster/run_bench.sh src/tasks.py ecg-fm-benchmarking/code/main_lite_ecg.py ecg-fm-benchmarking/code/clinical_ts/models/conf/data/ecg_ptbxl.yaml checkpoints/cpc/*.yaml envs/main/bin/pip envs/fm/bin/pip envs/main/pyvenv.cfg | sed "s#$1#<ROOT>#g" | md5sum | cut -c1-8); }
show() { (cd $1 && cat cluster/run_bench.sh src/tasks.py ecg-fm-benchmarking/code/clinical_ts/models/conf/data/ecg_ptbxl.yaml envs/fm/bin/pip | sed "s#$1#<ROOT>#g"); }
run() { BUNDLE_SRC_HOME=$S bash $1/remote/relocate.sh 2>&1 | tail -2 | sed "s#^#    #"; }
S=$W/srchome/polina.kleidman

echo "== 1 fresh, foreign path"; A=$W/a/ecg-fm-ood; mk $A $S; run $A; ref=$(sig $A); show $A | sed "s#^#    | #"
echo "   signature $ref; leftovers of source home: $(grep -rIl "$S/" $A --exclude=relocate.sh | wc -l)"
echo "== 2 rerun (idempotent)"; run $A; echo "   same: $([ $(sig $A) = $ref ] && echo yes || echo NO)"
echo "== 3 moved to another directory"; mkdir -p $W/b; mv $A $W/b/moved; A=$W/b/moved; run $A; echo "   same: $([ $(sig $A) = $ref ] && echo yes || echo NO)"
echo "== 4 moved into a path that extends the old one, then back up"; mkdir -p $W/b/moved2; mv $A $W/b/moved_x; mkdir -p $W/b/moved; mv $W/b/moved_x $W/b/moved/sub; A=$W/b/moved/sub; run $A; echo "   same: $([ $(sig $A) = $ref ] && echo yes || echo NO)"
mv $A $W/b/up; rmdir $W/b/moved; mv $W/b/up $W/b/moved; A=$W/b/moved; run $A; echo "   same: $([ $(sig $A) = $ref ] && echo yes || echo NO)"
echo "== 5 a newer part unpacked over the relocated tree"; mk $A $S; run $A; echo "   same: $([ $(sig $A) = $ref ] && echo yes || echo NO)"
echo "== 6 same absolute path as on the source cluster"; A=$S/ecg-fm-ood; mk $A $S; run $A; run $A; echo "   same: $([ $(sig $A) = $ref ] && echo yes || echo NO)"; show $A | sed -n 2,3p | sed "s#^#    | #"
echo "== 7 inside the source home, name extends the original"; A=$S/ecg-fm-ood_copy; mk $A $S; run $A; run $A; echo "   same: $([ $(sig $A) = $ref ] && echo yes || echo NO)"
echo "== 8 nested inside a directory named like the original"; A=$S/ecg-fm-ood/nested/ecg-fm-ood; mk $A $S; run $A; run $A; echo "   same: $([ $(sig $A) = $ref ] && echo yes || echo NO)"
echo "== 9 path with a space is refused"; A="$W/with space/ecg-fm-ood"; mkdir -p "$A/remote"; cp $R "$A/remote/"; BUNDLE_SRC_HOME=$S bash "$A/remote/relocate.sh" 2>&1 | tail -1 | sed "s#^#    #"
echo RTEST_DONE
