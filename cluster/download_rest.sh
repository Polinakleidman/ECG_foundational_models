#!/bin/bash
#SBATCH --job-name=ecg-dl-rest
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=/l/users/polina.kleidman/ecg-fm-ood/logs/dlrest_%j.out
# Small/medium downloads that do not need to wait behind the CinC-2021 file loop: SaMi-Trop, CODE-test, Chapman, SPH, Chongqing, checkpoints.
set -uo pipefail
ROOT=/l/users/polina.kleidman/ecg-fm-ood; RAW=$ROOT/data/raw; CKPT=$ROOT/checkpoints
mkdir -p $RAW $CKPT; cd $RAW
W="wget -q -c --tries=5 --timeout=60"
log(){ echo "[$(date +%H:%M:%S)] $*"; }
figshare_article(){ mkdir -p "$2"; curl -s "https://api.figshare.com/v2/articles/$1" | python3 -c '
import json,sys
for f in json.load(sys.stdin).get("files",[]): print(f["download_url"], f["name"])' | while read url name; do
    [ -s "$2/$name" ] || { log "  $name"; $W -O "$2/$name" "$url" || log "  FAILED $name"; }; done; }

log "SaMi-Trop"; mkdir -p samitrop; cd samitrop
$W -O exams.csv "https://zenodo.org/api/records/4905618/files/exams.csv/content"
[ -s exams.zip ] || $W -O exams.zip "https://zenodo.org/api/records/4905618/files/exams.zip/content"
unzip -q -o exams.zip; ls; cd $RAW
log "CODE-test"; mkdir -p code_test; cd code_test
[ -s data.zip ] || $W -O data.zip "https://zenodo.org/api/records/3765780/files/data.zip/content"
unzip -q -o data.zip; ls; cd $RAW
log "Chapman"; for a in 8360408 8360405 8360414 8360411 8361860 8378291; do figshare_article $a chapman; done
cd chapman; [ -d ECGData ] || unzip -q -o ECGData.zip; cd $RAW
log "SPH"; for a in 19738468 17912444 17912507 17912441 17914088; do figshare_article $a sph; done
cd sph; [ -d records ] || tar xzf records.tar.gz; ls | head; cd $RAW
log "Chongqing ACS 2026"; figshare_article 29925314 chongqing_acs
cd chongqing_acs; for z in *.zip; do unzip -q -o "$z"; done; find . -maxdepth 2 -type d; cd $RAW
log "checkpoints"
mkdir -p $CKPT/cpc $CKPT/ecg_founder $CKPT/ecg_fm
[ -s "$CKPT/cpc/ECG-CPC Checkpoint.zip" ] || $W -O "$CKPT/cpc/ECG-CPC Checkpoint.zip" https://ndownloader.figshare.com/files/58173919
cd $CKPT/cpc && unzip -q -o "ECG-CPC Checkpoint.zip"; cd $RAW
[ -s $CKPT/ecg_founder/12_lead_ECGFounder.pth ] || $W -O $CKPT/ecg_founder/12_lead_ECGFounder.pth https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/12_lead_ECGFounder.pth
[ -s $CKPT/ecg_fm/mimic_iv_ecg_physionet_pretrained.pt ] || $W -O $CKPT/ecg_fm/mimic_iv_ecg_physionet_pretrained.pt https://huggingface.co/wanglab/ecg-fm/resolve/main/mimic_iv_ecg_physionet_pretrained.pt
log "SUMMARY"; du -sh $RAW/* $CKPT/* 2>/dev/null; find $CKPT -type f | sed 's#.*/checkpoints/##'
