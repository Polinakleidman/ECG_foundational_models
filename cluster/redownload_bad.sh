#!/bin/bash
#SBATCH --job-name=redl_bad
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH --output=/l/users/polina.kleidman/ecg-fm-ood/logs/redl_%j.out
# Replace raw files that became unreadable after the Lustre OST0009/OST000a failure (2026-10-30).
# Files striped on OST 9/10 are found with `lfs find --ost`, unlinked (a metadata operation, works even when the
# data is unreadable) and re-created: CinC-2021 records are re-downloaded from PhysioNet (path from SHA256SUMS),
# Chapman/Chongqing records are re-extracted from their archives (the archives are on healthy OSTs). data/raw is
# pinned to a healthy OST (lfs setstripe) so the new files cannot land on 9/10 again.
# PTB-XL / SPH / PTB / SaMi-Trop raw files are NOT repaired: their preprocessed memmaps are complete and readable.
set -uo pipefail
RAW=/l/users/polina.kleidman/ecg-fm-ood/data/raw
# every sub-directory is pinned to a healthy OST (lfs setstripe -o 2), otherwise new files can land on OST 9/10 and writes hang
find $RAW -type d | while read d; do lfs setstripe -o 2 "$d" 2>/dev/null; done
cd $RAW
W="wget -q -c --tries=5 --timeout=60"
BAD_OSTS=${BAD_OSTS:-"9 10 12"}   # dead OSTs (2026-10-30: 9,10; 2026-11-02: 12), as lfs check osts reports them
OSTARGS=$(for o in $BAD_OSTS; do printf -- "--ost %s " $o; done)
bad() { lfs find "$1" $OSTARGS -type f 2>/dev/null; }
# unlink of a file on a dead OST blocks forever (object destroy), but rename is MDT-only: quarantine instead of rm
QUAR=/l/users/polina.kleidman/ecg-fm-ood/data/raw_quarantine
quar() { mkdir -p "$QUAR/$(dirname "$1")"; mv "$1" "$QUAR/$1"; }

echo "=== CinC-2021 sources"
[ -s SHA256SUMS_2021.txt ] || $W -O SHA256SUMS_2021.txt https://physionet.org/files/challenge-2021/1.0.3/SHA256SUMS.txt
# local dir name -> directory name on PhysioNet (training/<pn>/)
declare -A PN=([georgia]=georgia [ningbo]=ningbo [cpsc2018]=cpsc_2018 [cpsc_extra]=cpsc_2018_extra)
for src in georgia ningbo cpsc2018 cpsc_extra; do
  pn=${PN[$src]}
  n=$(bad $src | wc -l); echo "$src: $n unreadable files"
  bad $src | while read f; do quar "$f"; done
  # re-download anything missing (unreadable ones just removed + files the original download never finished)
  grep "training/$pn/" SHA256SUMS_2021.txt | awk '{print $2}' | \
    xargs -P 8 -I{} sh -c 'f={}; b=${f##*/}; [ -s '"$src"'/$b ] || timeout 900 wget -q -c --tries=5 --timeout=60 -O '"$src"'/$b "https://physionet.org/files/challenge-2021/1.0.3/$f"'
  echo "$src: now $(ls $src | wc -l) files, expected $(grep -c "training/$pn/" SHA256SUMS_2021.txt); still unreadable: $(bad $src | wc -l)"
done

echo "=== Chapman (re-extract from ECGData.zip)"
bad chapman | sed "s#^chapman/##" | while read f; do quar "chapman/$f"; echo "$f"; done > /tmp/chapman_bad_$$.txt
if [ -s /tmp/chapman_bad_$$.txt ]; then
  grep "^ECGData/" /tmp/chapman_bad_$$.txt | (cd chapman && xargs -d '\n' unzip -q -o ECGData.zip 2>&1 | grep -v "^$" | head -5)
  # non-archive files (xlsx metadata) come from figshare: re-download by name
  grep -v "^ECGData/" /tmp/chapman_bad_$$.txt | while read f; do echo "chapman metadata file lost: $f (re-run download_data.sh figshare step)"; done
fi
echo "chapman: $(ls chapman/ECGData | wc -l) records in ECGData; still unreadable: $(bad chapman | wc -l)"

echo "=== Chongqing ACS (re-extract from zips)"
bad chongqing_acs | sed "s#^chongqing_acs/##" > /tmp/cq_bad_$$.txt
echo "chongqing: $(wc -l < /tmp/cq_bad_$$.txt) unreadable"
while read f; do quar "chongqing_acs/$f"; done < /tmp/cq_bad_$$.txt
cd chongqing_acs
for z in ECG_row_data.zip ECG_median_data.zip CSV.zip; do
  pref=$(unzip -Z1 $z | head -1 | cut -d/ -f1)
  grep "^$pref/" /tmp/cq_bad_$$.txt | xargs -d '\n' -r unzip -q -o $z 2>&1 | head -3
done
cd $RAW
echo "chongqing: still unreadable: $(bad chongqing_acs | wc -l)"
rm -f /tmp/chapman_bad_$$.txt /tmp/cq_bad_$$.txt

echo "=== summary of remaining unreadable raw files per source"
for s in $(ls -d */); do printf "%-16s %s\n" "$s" "$(bad $s | wc -l)"; done
echo DONE
