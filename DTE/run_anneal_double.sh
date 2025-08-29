#!/bin/bash
#SBATCH --partition=unkillable
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH --output=output/experiment-%A.%a.out
#SBATCH --error=output/error/experiment-%A.%a.out

echo "My SLURM_ARRAY_JOB_ID is $SLURM_ARRAY_JOB_ID."
echo "My SLURM_ARRAY_TASK_ID is $SLURM_ARRAY_TASK_ID"

# make sure to change the environment
export WANDB_API_KEY=604952a337183d7d8617cc5d8ad40364aed7f593
module load python/3.10
source ~/.DTEvenv/bin/activate
module load cuda/12.6.0
srun python -u run_anneal_double.py --seed 0 --setting semi
