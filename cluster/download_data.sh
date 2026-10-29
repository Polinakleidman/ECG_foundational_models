#!/bin/bash
#SBATCH --job-name=ecg-download
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/l/users/polina.kleidman/ecg-fm-ood/logs/download_%j.out
# Downloads all open datasets + checkpoints used in the project. Idempotent (wget -c / skip if present).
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

# ---------- PhysioNet (open) ----------
log "PTB-XL"
$W -r -N -np -nH --cut-dirs=2 -P ptb-xl -R "index.html*" https://physionet.org/files/ptb-xl/1.0.3/ && log "  done"

log "PhysioNet/CinC Challenge 2021 (CPSC2018, CPSC-Extra, Georgia, Ningbo, Chapman, PTB)"
$W -r -N -np -nH --cut-dirs=2 -P challenge-2021 -R "index.html*" https://physionet.org/files/challenge-2021/1.0.3/ && log "  done"

# ---------- Zenodo ----------
log "CODE-15% (46 GB, 18 parts, 4 parallel)"
mkdir -p code15; cd code15
$W -O exams.csv "https://zenodo.org/api/records/4916206/files/exams.csv/content"
seq 0 17 | xargs -P 4 -I{} sh -c '[ -s exams_part{}.zip ] || wget -q -c --tries=5 -O exams_part{}.zip "https://zenodo.org/api/records/4916206/files/exams_part{}.zip/content"'
for i in $(seq 0 17); do [ -s exams_part$i.hdf5 ] || unzip -q -o exams_part$i.zip; done
ls -la | head -5; cd $RAW; log "  done"

log "SaMi-Trop (Chagas positives)"
mkdir -p samitrop; cd samitrop
$W -O exams.csv "https://zenodo.org/api/records/4905618/files/exams.csv/content"
[ -s exams.zip ] || $W -O exams.zip "https://zenodo.org/api/records/4905618/files/exams.zip/content"
unzip -q -o exams.zip; cd $RAW; log "  done"

log "CODE-test"
mkdir -p code_test; cd code_test
[ -s data.zip ] || $W -O data.zip "https://zenodo.org/api/records/3765780/files/data.zip/content"
unzip -q -o data.zip; cd $RAW; log "  done"

# ---------- figshare ----------
log "Chapman (collection 4560497)"
for a in 8360408 8360405 8360414 8360411 8361860 8378291; do figshare_article $a chapman; done
cd chapman; [ -d ECGData ] || unzip -q -o ECGData.zip; cd $RAW; log "  done"

log "SPH / Shandong (collection 5779802)"
for a in 19738468 17912444 17912507 17912441 17914088; do figshare_article $a sph; done
cd sph; for z in *.zip; do unzip -q -o "$z"; done 2>/dev/null; cd $RAW; log "  done"

log "Chongqing ACS 2026 (article 29925314)"
figshare_article 29925314 chongqing_acs
cd chongqing_acs; for z in *.zip; do unzip -q -o "$z"; done; cd $RAW; log "  done"

# ---------- checkpoints ----------
log "ECG-CPC checkpoint"
mkdir -p $CKPT/cpc; [ -s "$CKPT/cpc/ECG-CPC Checkpoint.zip" ] || $W -O "$CKPT/cpc/ECG-CPC Checkpoint.zip" https://ndownloader.figshare.com/files/58173919
cd $CKPT/cpc && unzip -q -o "ECG-CPC Checkpoint.zip"; find . -type f | head; cd $RAW

log "ECGFounder (HF)"
mkdir -p $CKPT/ecg_founder
[ -s $CKPT/ecg_founder/12_lead_ECGFounder.pth ] || $W -O $CKPT/ecg_founder/12_lead_ECGFounder.pth https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/12_lead_ECGFounder.pth

log "ECG-FM (HF)"
mkdir -p $CKPT/ecg_fm
[ -s $CKPT/ecg_fm/mimic_iv_ecg_physionet_pretrained.pt ] || $W -O $CKPT/ecg_fm/mimic_iv_ecg_physionet_pretrained.pt https://huggingface.co/wanglab/ecg-fm/resolve/main/mimic_iv_ecg_physionet_pretrained.pt

log "Label mappings 2021.xlsx -> challenge folders"
for d in cpsc2018 cpsc_extra georgia ningbo; do mkdir -p $RAW/$d; cp "$ROOT/ecg-fm-benchmarking/Label mappings 2021.xlsx" $RAW/$d/; done

log "SUMMARY"; du -sh $RAW/* $CKPT/* 2>/dev/null
