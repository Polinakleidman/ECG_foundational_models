To: hpc.admins@mbzuai.ac.ae
Subject: DANA /l/users Lustre: OST0009 and OST000a return I/O errors, files hang on read

Dear HPC team,

Since around 30 October, reading files on /l/users (Lustre) hangs for me on both the login node (ciai-login-1) and compute nodes (observed on cn-11 and in an interactive srun session today). Metadata operations (ls, stat, lfs find) work; reading file contents blocks indefinitely in uninterruptible I/O, so `timeout` cannot kill the process.

`lfs check osts` on the login node reports:

    lfs check: error: check 'l-OST0009-osc-ffff88ee3f53b800': Input/output error (5)
    lfs check: error: check 'l-OST000a-osc-ffff88ee3f53b800': Input/output error (5)

(the other 36 OSTs are active). On the compute node `lfs check osts` itself hangs.

Every file I checked that hangs is striped on OST index 9 or 10 (`lfs getstripe`), and files on other OSTs read fine. Under /l/users/polina.kleidman, `lfs find --ost 9 --ost 10` lists about 2,400 files of my Python environment (envs/lightning3, including lib/python3.13/os.py, so the interpreter cannot start), 10,500 raw data files (ecg-fm-ood/data/raw) and 200 files of a code checkout. My Slurm jobs (e.g. 354848 on cn-11) have been hanging at the first Python import since then.

Could you let me know:
1. whether OST0009/OST000a are expected to come back with the data intact, and a rough ETA;
2. if not, whether I should recreate the affected files myself (I can rebuild the environment and re-download the data), and whether the two OSTs are already deactivated for new allocations so new files do not land on them.

My account: polina.kleidman (uid 2899), partition cscc-gpu-p / cscc-cpu-p.

Thank you,
Polina Kleidman
