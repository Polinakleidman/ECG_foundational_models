#!/bin/bash
#SBATCH --job-name=redl_cinc
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/home/polina.kleidman/ecg-fm-ood/logs/redl_cinc_%j.out
# Clean, checksum-verified copy of the CinC-2021 sources whose 2026-11-03 preprocessing skipped unreadable records
# (Ningbo 10,209 of 34,905; CPSC2018 72 of 6,877; CPSC-Extra 76 of 3,453; the raw copy was on the failed Lustre volume).
# Downloads into the NFS home (data/raw_home/<name>), verifies every file against PhysioNet's SHA256SUMS, re-fetches
# mismatches, and prints the counts. Idempotent: a re-run only fetches what is missing or wrong.
#   sbatch cluster/redownload_cinc.sh [name ...]      names: ningbo cpsc2018 cpsc_extra georgia (default: first three)
set -uo pipefail
ROOT=/home/polina.kleidman/ecg-fm-ood
RAW=$ROOT/data/raw_home
mkdir -p $RAW; cd $RAW
BASE=https://physionet.org/files/challenge-2021/1.0.3
[ -s SHA256SUMS_2021.txt ] || wget -q --tries=5 --timeout=60 -O SHA256SUMS_2021.txt $BASE/SHA256SUMS.txt
declare -A PN=([georgia]=georgia [ningbo]=ningbo [cpsc2018]=cpsc_2018 [cpsc_extra]=cpsc_2018_extra)
[ $# -eq 0 ] && set -- ningbo cpsc2018 cpsc_extra
for dst in "$@"; do
  pn=${PN[$dst]}; mkdir -p $dst
  grep " training/$pn/" SHA256SUMS_2021.txt | grep -E "\.(hea|mat)$" > $dst.sums       # "<sha256>  training/<pn>/gN/<file>"
  n=$(wc -l < $dst.sums); echo "[$(date +%H:%M:%S)] $dst: $n files expected"
  for pass in 1 2 3; do
    # files that are missing or whose checksum differs
    awk '{f=$2; sub(/.*\//,"",f); print $1"  "f}' $dst.sums > $dst.local.sums
    (cd $dst && sha256sum --quiet -c ../$dst.local.sums 2>/dev/null | sed -E 's/: (FAILED.*)$//' ) > $dst.bad 2>/dev/null
    nb=$(wc -l < $dst.bad); echo "[$(date +%H:%M:%S)] $dst pass $pass: $nb files missing or wrong"
    [ "$nb" -eq 0 ] && break
    # map the bare names back to their PhysioNet paths and fetch (no -c: a wrong file is replaced, not continued)
    awk 'NR==FNR{bad[$1]=1; next} {f=$2; sub(/.*\//,"",f); if (f in bad) print $2}' $dst.bad $dst.sums | \
      xargs -P 16 -I{} sh -c 'f={}; b=${f##*/}; wget -q --tries=5 --timeout=60 -O '"$dst"'/$b.part "'"$BASE"'/$f" && mv '"$dst"'/$b.part '"$dst"'/$b'
  done
  echo "[$(date +%H:%M:%S)] $dst: $(ls $dst | grep -c '\.hea$') headers, $(ls $dst | grep -c '\.mat$') signal files, unverified: $(wc -l < $dst.bad)"
  cp "$ROOT/ecg-fm-benchmarking/Label mappings 2021.xlsx" $dst/ 2>/dev/null
done
echo DONE
