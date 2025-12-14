# !/bin/bash
FOLDER_PATH="./results/mnist/2025_10_10_003514"
UNLEARNED_FOLDER_PATH="./results/mnist/2025_10_10_174907"

CUDA_VISIBLE_DEVICES="0" python generate_samples.py --ckpt_folder $FOLDER_PATH --label_to_generate 0 --n_samples 1000 &&
CUDA_VISIBLE_DEVICES="0" python generate_samples.py --ckpt_folder $UNLEARNED_FOLDER_PATH --label_to_generate 0 --n_samples 1000

echo "Samples generation complete!"