#!/bin/bash
#SBATCH --partition=main
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name="DAE"
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH --output=output/experiment-%j.out
#SBATCH --error=output/error/experiment-%j.out

echo "Starting batch processing of all config files"
echo "Job ID: $SLURM_JOB_ID"

# Define the array of config files (removing .npz extension and adding .yaml)
config_files=(
    "10_cover.yaml" "11_donors.yaml" "12_fault.yaml" "13_fraud.yaml" "14_glass.yaml"
    "15_Hepatitis.yaml" "16_http.yaml" "17_InternetAds.yaml" "18_Ionosphere.yaml" "19_landsat.yaml"
    "1_ALOI.yaml" "20_letter.yaml" "21_Lymphography.yaml" "22_magic.gamma.yaml" "23_mammography.yaml"
    "24_mnist.yaml" "25_musk.yaml" "26_optdigits.yaml" "27_PageBlocks.yaml" "28_pendigits.yaml"
    "29_Pima.yaml" "2_annthyroid.yaml" "30_satellite.yaml" "31_satimage-2.yaml" "32_shuttle.yaml"
    "33_skin.yaml" "34_smtp.yaml" "35_SpamBase.yaml" "36_speech.yaml" "37_Stamps.yaml"
    "38_thyroid.yaml" "39_vertebral.yaml" "3_backdoor.yaml" "40_vowels.yaml" "41_Waveform.yaml"
    "42_WBC.yaml" "43_WDBC.yaml" "44_Wilt.yaml" "45_wine.yaml" "46_WPBC.yaml"
    "47_yeast.yaml" "4_breastw.yaml" "5_campaign.yaml" "6_cardio.yaml" "7_Cardiotocography.yaml"
    "8_celeba.yaml" "9_census.yaml"
)
# config_files=(
#     "17_InternetAds.yaml"
# )
# make sure to change the environment
export WANDB_API_KEY=604952a337183d7d8617cc5d8ad40364aed7f593
module load python/3.10
source ~/.DTEvenv/bin/activate
module load cuda/12.6.0

# Loop through all config files
for config_file in "${config_files[@]}"; do
    echo "Processing config: configs/$config_file"
    # srun python run.py --config configs/$config_file --model GDAE --point_selection random
    srun python run.py --config configs/$config_file --model GDAE --point_selection low
    srun python run.py --config configs/$config_file --model GDAE --point_selection high
    # srun python run.py --config configs/$config_file --model GDAE_time_embedding
    # srun python run.py --config configs/$config_file --model GDAE_no_annealing
    echo "Completed: configs/$config_file"
    echo "---"
done