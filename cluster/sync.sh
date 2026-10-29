#!/bin/bash
# Push local project files (not data) to the cluster project dir.
rsync -az --exclude data --exclude checkpoints --exclude logs --exclude outputs --exclude .git --exclude cluster/queue.txt --exclude cluster/queue.done \
  /Users/polinakleidman/DL_bio/ecg-fm-ood/ dana:/l/users/polina.kleidman/ecg-fm-ood/
