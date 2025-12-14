# !/bin/bash
FOLDER_PATH="./results/mnist/2025_10_10_003514"

CUDA_VISIBLE_DEVICES="0" python calculate_fim.py --ckpt_folder $FOLDER_PATH &&
CUDA_VISIBLE_DEVICES="0" python train_forget.py --ckpt_folder $FOLDER_PATH --label_to_drop 0 --lmbda 100

echo "Unlearning complete!"