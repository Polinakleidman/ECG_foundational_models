# ECG foundation models under distribution shift (CBIO7401 project)

Reproduction of Al-Masud, Lopez Alcaraz & Strodthoff, *Benchmarking ECG Foundational Models: A Reality Check Across Clinical Tasks* (ICLR 2026, arXiv:2509.25095), extended to cross-country evaluation, two unseen tasks (Chongqing ACS 2026, Chagas / PhysioNet 2025), label efficiency under shift, calibration and subgroup analysis.

Layout
- `cluster/` – Slurm scripts for the MBZUAI DANA cluster (data download, environment, job templates)
- `src/` – our own code (label harmonization, cross-domain evaluation, calibration)
- `notes/` – running log of decisions and results

Upstream code: https://github.com/AI4HealthUOL/ecg-fm-benchmarking (cloned on the cluster at `/l/users/polina.kleidman/ecg-fm-ood/ecg-fm-benchmarking`).
