#!/bin/bash
# Builds report/report.pdf: tables are computed from the CSV snapshots (src/report_tables.py), text from report.src.md.
#   bash report/build.sh [results.csv] [analysis.csv]     (defaults: the newest snapshots in notes/)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
RES=${1:-$(ls notes/results_2*.csv | sort | tail -1)}
ANA=${2:-$(ls notes/analysis_2*.csv | sort | tail -1)}
echo "results: $RES   analysis: $ANA"
$PY src/report_tables.py "$RES" "$ANA" report/report.src.md report/report.md
cd report
pandoc report.md -o report.pdf --pdf-engine=tectonic --columns=10000 \
  -V papersize=a4 -V geometry:margin=2.1cm -V fontsize=10pt -V mainfont="Times New Roman" -V mathfont="STIX Two Math" -V monofont="Menlo" -V monofontoptions="Scale=0.82" \
  -V colorlinks=true -V linkcolor=black -V urlcolor=black -H header.tex 2>&1 | grep -v "^warning: .*Overfull\|^warning: .*Underfull" | grep -i "error\|Missing character\|could not represent" | sort | uniq -c | head -20 || true
ls -la report.pdf
