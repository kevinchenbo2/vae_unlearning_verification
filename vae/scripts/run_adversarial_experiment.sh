#!/bin/bash
# Run adversarial training experiment for VAE unlearning
# Usage: bash scripts/run_adversarial_experiment.sh <PRETRAINED_FOLDER_PATH>
#
# Example:
#   bash scripts/run_adversarial_experiment.sh ./results/mnist/2025_10_10_003514

set -e

if [ -z "$1" ]; then
    echo "Usage: bash scripts/run_adversarial_experiment.sh <PRETRAINED_FOLDER_PATH>"
    echo "  PRETRAINED_FOLDER_PATH: path to the pretrained VAE folder (must contain ckpts/ckpt.pt and fisher_dict.pkl)"
    exit 1
fi

PRETRAINED_FOLDER_PATH="$1"
LABEL_TO_DROP=0
LMBDA=100
N_ITERS=10000

echo "=============================================="
echo "Adversarial Unlearning Experiment"
echo "Pretrained model: ${PRETRAINED_FOLDER_PATH}"
echo "=============================================="

# Step 1: Run standard SA unlearning (baseline)
echo ""
echo "[Step 1/3] Running standard SA unlearning (baseline)..."
CUDA_VISIBLE_DEVICES="0" python train_forget.py \
    --ckpt_folder "$PRETRAINED_FOLDER_PATH" \
    --label_to_drop $LABEL_TO_DROP \
    --lmbda $LMBDA \
    --n_iters $N_ITERS

# Find the most recent results folder (baseline)
SA_FOLDER=$(ls -dt results/mnist/*/  | head -1)
echo "Baseline SA model saved to: ${SA_FOLDER}"

# Step 2: Run adversarial SA unlearning
echo ""
echo "[Step 2/3] Running adversarial SA unlearning..."
CUDA_VISIBLE_DEVICES="0" python train_forget_adversarial.py \
    --ckpt_folder "$PRETRAINED_FOLDER_PATH" \
    --label_to_drop $LABEL_TO_DROP \
    --lmbda $LMBDA \
    --n_iters $N_ITERS \
    --use_adv_training \
    --adv_epsilon 0.11 \
    --adv_steps 7 \
    --adv_step_size 0.02 \
    --adv_weight 1.0

# Find the most recent results folder (adversarial)
ADV_SA_FOLDER=$(ls -dt results/mnist/*/  | head -1)
echo "Adversarial SA model saved to: ${ADV_SA_FOLDER}"

# Step 3: Compare both models
echo ""
echo "[Step 3/3] Evaluating adversarial robustness..."
CUDA_VISIBLE_DEVICES="0" python evaluate_adversarial_robustness.py \
    --model_paths "$SA_FOLDER" "$ADV_SA_FOLDER" \
    --model_names "SA" "Adversarial-SA" \
    --pretrained_path "${PRETRAINED_FOLDER_PATH}/ckpts/ckpt.pt" \
    --label_to_attack $LABEL_TO_DROP \
    --epsilons 0.0 0.05 0.11 0.15 0.2 0.3 \
    --n_steps 40 \
    --n_samples 1000 \
    --output_dir ./robustness_results

echo ""
echo "=============================================="
echo "Experiment complete!"
echo "Baseline SA:      ${SA_FOLDER}"
echo "Adversarial SA:   ${ADV_SA_FOLDER}"
echo "Results:          ./robustness_results/"
echo "=============================================="
