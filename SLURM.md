# SLURM cluster use

You can connect to the SLURM cluster using `ssh dei`. Once connected, you can submit jobs using `sbatch` and check the status of your jobs using `squeue` or `squeue --me` to know about your jobs. Do not cancel, stop or modify any previous jobs that is not yours. You can also use `sacct` to check the status of your jobs after they have completed. If you need to cancel a job, you can use `scancel <job_id>`.

Do not run scripts directly on the cluster, always submit them as jobs using `sbatch`. This ensures that your jobs are properly scheduled and do not interfere with other users' jobs. If you need to run a script interactively, you can use `srun`. Note that uv is installed on the cluster, if you use it clean always the cache and the lockfile to avoid issues with dependencies. You can do this by running `uv sync --all-groups --no-cache` before running your script.

The main folder where is saved this repo on the cluster is `/home/spanio/jobs/sonic-taste-regressor`. The repo is cloned using git and you can pull the latest changes using `git pull`. You can also create a new branch if you want to work on a specific feature or bug fix.

The cluster has only one partition called `allgroups`, on this cluster there are many nodes with different hardware, to run on gpu we should always specify the gpu type using `--gres=gpu:<gpu_type>`, for example `--gres=gpu:l40s` or `--gres=gpu:a40` or `--gres=gpu:rtx`. You can also specify the number of gpus you want to use using `--gres=gpu:<gpu_type>:<num_gpus>`, for example `--gres=gpu:l40s:2`. Available gpus are `l40s` (that has 48GB of vRAM), `a40` (that has 48 GB of vRAM) and `rtx` (that has 24 GB of vRAM). The maximum number of CPUs you can use is 48. You can also specify the amount of memory you want to use using `--mem=<amount>`, for example `--mem=128G`. The maximum amount of memory you can use is 1TB. The maximum amount of GPUs that we are allowed to use at the same time is 8. The maximum time allowed for a job in the cluster is 35 days. Of course you can use less resources and less time if you want, but you cannot use more than the maximum allowed.

Before submitting a job have a look at the queue and check the status of the nodes using `sinfo` to see if there are available resources for your job. If there are no available resources choose the nodes with less extimated waiting time.

This is the available hardware on the cluster:

- runner-[01-03] Three nodes with 48 CPU cores (4x Intel Xeon Gold 5118 CPU @ 2.30/3.20GHz), 1.5TB RAM
- runner-[04-06] Three nodes with 72 CPU cores (4x Intel Xeon Gold 5220 CPU @ 2.20/3.90GHz), 2TB RAM, 1 GPU Nvidia Quadro P2000
- runner-[07-10] Four nodes with 96 CPU cores (4x Intel Xeon Gold 6252N CPU @ 2.30/3.60GHz), 3TB RAM
- runner-11 192 CPU cores (8x Intel Xeon Platinum 8260 CPU @ 2.40/3.90GHz), 6TB RAM
- runner-[12-19] 32 CPU cores (2x Intel Xeon CPU E5-2683 v4 @ 2.10GHz), 500GB RAM
- gpu1 24 CPU cores (2x Intel Xeon Gold 5118 CPU @ 2.30/3.20GHz), 1TB RAM, 8 GPUs Nvidia A40
- gpu[2-3] Two nodes with 32 CPU cores (2x Intel Xeon Gold 5218 CPU @ 2.30/3.90GHz), 1.5TB RAM, 8 GPUs Nvidia RTX 3090
- gpu4 32 CPU cores (2x Intel Xeon Gold 5218 CPU @ 2.30/3.90GHz), 1.5TB RAM, 5 GPUs Nvidia RTX 3090 and 3 GPUs Nvidia A40
- gpu[5-6] Two nodes with 64 CPU cores (2x Intel Xeon Platinum 8358 CPU @ 2.60/3.40GHz), 1TB RAM, 10 GPUs Nvidia A40
- gpu7 48 CPU cores (2x AMD EPYC 9224 CPU @ 2.50/3.70GHz), 1.5TB RAM, 8 GPUs Nvidia L40S

## Paths and storage

The main directory has a limited amount of storage, therefore we will just save the uv python environment and the code of the repo there. The path is `/home/spanio/jobs/sonic-taste-regressor`.
For the data and the results we will use a network file system at `/nfsd/voce/machine_learning/experiments/sonic-taste-regressor/`, here you can save datasets, checkpoints, results, and you should save the hugging face cache in this path as well. The path for the huggingface cache is `/nfsd/voce/machine_learning/experiments/sonic-taste-regressor/huggingface_cache`.
While a job is running it has access to a local temporary storage on the node, this storage is much faster than the network file system, therefore it is recommended to copy the data from the network file system to the local storage at the beginning of the job and copy the results back to the network file system at the end of the job. The path for the local storage is `/ext/`.
Use `rsync` to copy the data from the network file system to the local storage and vice versa, for example `rsync -av /nfsd/voce/machine_learning/experiments/sonic-taste-regressor/data/splits_full/train.jsonl /ext/data/splits_full/train.jsonl` to copy the train.jsonl file from the network file system to the local storage.
The sonic-taste-regressor cache should live in the network file system as well, you can set the path for the cache using the `--cache-dir` flag when running the uv commands, for example `uv run sonic-taste-cache --encoder clap --cache-dir /nfsd/voce/machine_learning/experiments/sonic-taste-regressor/cache/clap`.

## Mandatory rules

1. Always ask before running a command on the cluster.
2. Do not run scripts directly on the cluster, always submit them as jobs using `sbatch` or `srun`.
3. Do not cancel, stop or modify any previous jobs that is not yours.
