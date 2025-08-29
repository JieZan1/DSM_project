#!/bin/bash
#SBATCH --partition=main
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=8:00:00
#SBATCH --output=output/experiment-%A.%a.out
#SBATCH --error=output/error/experiment-%A.%a.out

echo "My SLURM_ARRAY_JOB_ID is $SLURM_ARRAY_JOB_ID."
echo "My SLURM_ARRAY_TASK_ID is $SLURM_ARRAY_TASK_ID"

# make sure to change the environment
export WANDB_API_KEY=604952a337183d7d8617cc5d8ad40364aed7f593
module load python/3.10
source ~/.DTEvenv/bin/activate
module load cuda/12.6.0
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_neighbor_difference
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_time_embedding
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_fixed_randn
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_std_dispersion
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_visualize_all_metrics_dsm
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_dsm
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_angle_from_mean
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_test_for_best_predict
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_scaler
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_X_test_as_metric --selection low
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_X_test_as_metric --selection high
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_uniform_noise
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_low_vs_high 
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_base_annealing
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_predict_SVM
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_predict_EE
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_knn
srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_nb_cosine
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_discrete_sigma
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_neighbor_differences
# srun python -u ../run.py --seed 0 --setting semi --model ScoreMatching_norm
