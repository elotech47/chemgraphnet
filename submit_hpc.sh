#!/bin/bash
#SBATCH --job-name=universal-chemgnn
#SBATCH --output=logs/universal-chemgnn_%j.out
#SBATCH --error=logs/universal-chemgnn_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --partition=gpu

# Create logs directory
mkdir -p logs

# Load modules (adjust for your HPC system)
module load cuda/11.8
module load python/3.9
module load gcc/9.3.0

# Activate virtual environment (if using one)
# source /path/to/your/venv/bin/activate

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:${PWD}"

# Install dependencies (if needed)
pip install -r requirements.txt

# Login to wandb (you'll need to set your API key)
export WANDB_API_KEY="your_api_key_here"

# Run training
python universal_chemgnn.py \
    --config config.json \
    --device cuda \
    --project "universal-chemgnn" \
    --entity "your_username"

echo "Training completed!"
