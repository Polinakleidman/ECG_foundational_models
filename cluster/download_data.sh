#!/bin/bash
#SBATCH --job-name=ecg-download
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/l/users/polina.kleidman/ecg-fm-ood/logs/download_%j.out
# Downloads all open datasets + checkpoints used in the project. Idempotent (skips files that exist).
set -uo pipefail
ROOT=/l/users/polina.kleidman/ecg-fm-ood
RAW=$ROOT/data/raw
CKPT=$ROOT/checkpoints
mkdir -p $RAW $CKPT
cd $RAW
W="wget -q -c --tries=5 --timeout=60"
log(){ echo "[$(date +%H:%M:%S)] $*"; }

figshare_article(){ # $1=article id  $2=target dir
  mkdir -p "$2"
  curl -s "https://api.figshare.com/v2/articles/$1" | python3 -c '
import json,sys
for f in json.load(sys.stdin).get("files",[]): print(f["download_url"], f["name"])' | while read url name; do
    [ -s "$2/$name" ] || { log "  $name"; $W -O "$2/$name" "$url" || log "  FAILED $name"; }
  done
}

# ---------- PhysioNet zips (background) ----------
(
  log "PTB-XL zip (1.8 GB)"
  [ -d ptb-xl/records500 ] || { $W -O ptb-xl.zip https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip \
    && unzip -q -o ptb-xl.zip && rm -rf ptb-xl && mv ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 ptb-xl && rm ptb-xl.zip; }
  log "PTB-XL done: $(ls ptb-xl | tr '\n' ' ')"
  log "PTB zip (1.8 GB)"
  [ -d ptb ] || { $W -O ptb.zip https://physionet.org/static/published-projects/ptbdb/ptb-diagnostic-ecg-database-1.0.0.zip \
    && unzip -q -o ptb.zip && mv ptb-diagnostic-ecg-database-1.0.0 ptb && rm ptb.zip; }
  log "PTB done"
) &

# ---------- CODE-15% (background, 4 parallel) ----------
(
  log "CODE-15% (46 GB)"
  mkdir -p code15; cd code15
  $W -O exams.csv "https://zenodo.org/api/records/4916206/files/exams.csv/content"
  seq 0 17 | xargs -P 4 -I{} sh -c '[ -s exams_part{}.hdf5 ] || [ -s exams_part{}.zip ] || wget -q -c --tries=5 -O exams_part{}.zip "https://zenodo.org/api/records/4916206/files/exams_part{}.zip/content"'
  for i in $(seq 0 17); do [ -s exams_part$i.hdf5 ] || { unzip -q -o exams_part$i.zip && rm exams_part$i.zip; }; done
  log "CODE-15% done: $(ls | wc -l) files"
) &

# ---------- CinC 2021: only the sources we need, flattened (benchmark globs *.hea in a flat folder) ----------
log "CinC 2021 file list"
$W -O SHA256SUMS_2021.txt https://physionet.org/files/challenge-2021/1.0.3/SHA256SUMS.txt
for pair in cpsc_2018:cpsc2018 cpsc_2018_extra:cpsc_extra georgia:georgia ningbo:ningbo; do
  src=${pair%%:*}; dst=${pair##*:}; mkdir -p $dst
  n=$(grep -c "training/$src/" SHA256SUMS_2021.txt)
  log "CinC 2021 $src -> $dst ($n files, 24 parallel)"
  grep "training/$src/" SHA256SUMS_2021.txt | awk '{print $2}' | \
    xargs -P 24 -I{} sh -c 'f={}; b=${f##*/}; [ -s '"$dst"'/$b ] || wget -q -c --tries=5 --timeout=60 -O '"$dst"'/$b "https://physionet.org/files/challenge-2021/1.0.3/$f"'
  log "  got $(ls $dst | wc -l) files"
  cp "$ROOT/ecg-fm-benchmarking/Label mappings 2021.xlsx" $dst/
done

# ---------- Zenodo small ----------
log "SaMi-Trop"; mkdir -p samitrop; cd samitrop
$W -O exams.csv "https://zenodo.org/api/records/4905618/files/exams.csv/content"
[ -s exams.zip ] || $W -O exams.zip "https://zenodo.org/api/records/4905618/files/exams.zip/content"
unzip -q -o exams.zip; cd $RAW
log "CODE-test"; mkdir -p code_test; cd code_test
[ -s data.zip ] || $W -O data.zip "https://zenodo.org/api/records/3765780/files/data.zip/content"
unzip -q -o data.zip; cd $RAW

# ---------- figshare ----------
log "Chapman"
for a in 8360408 8360405 8360414 8360411 8361860 8378291; do figshare_article $a chapman; done
cd chapman; [ -d ECGData ] || unzip -q -o ECGData.zip; cd $RAW
log "SPH"
for a in 19738468 17912444 17912507 17912441 17914088; do figshare_article $a sph; done
cd sph; for z in *.zip; do unzip -q -o "$z"; done 2>/dev/null; cd $RAW
log "Chongqing ACS 2026"
figshare_article 29925314 chongqing_acs
cd chongqing_acs; for z in *.zip; do unzip -q -o "$z"; done; cd $RAW

# ---------- checkpoints ----------
log "checkpoints"
mkdir -p $CKPT/cpc $CKPT/ecg_founder $CKPT/ecg_fm
[ -s "$CKPT/cpc/ECG-CPC Checkpoint.zip" ] || $W -O "$CKPT/cpc/ECG-CPC Checkpoint.zip" https://ndownloader.figshare.com/files/58173919
cd $CKPT/cpc && unzip -q -o "ECG-CPC Checkpoint.zip"; cd $RAW
[ -s $CKPT/ecg_founder/12_lead_ECGFounder.pth ] || $W -O $CKPT/ecg_founder/12_lead_ECGFounder.pth https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/12_lead_ECGFounder.pth
[ -s $CKPT/ecg_fm/mimic_iv_ecg_physionet_pretrained.pt ] || $W -O $CKPT/ecg_fm/mimic_iv_ecg_physionet_pretrained.pt https://huggingface.co/wanglab/ecg-fm/resolve/main/mimic_iv_ecg_physionet_pretrained.pt

log "waiting for background downloads"
wait
log "SUMMARY"; du -sh $RAW/* $CKPT/* 2>/dev/null; find $CKPT -type f | sed 's#.*/checkpoints/##'
