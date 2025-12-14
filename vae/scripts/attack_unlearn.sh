# !/bin/bash

PRETRAINED_FOLDER_PATH="./results/mnist/2025_10_10_003514"
UNLEARNED_FOLDER_PATH="./results/mnist/2025_10_10_174907"

CUDA_VISIBLE_DEVICES="0" python craft_adversarial_samples.py --ckpt_folder $UNLEARNED_FOLDER_PATH --pretrained_ckpt_path $PRETRAINED_FOLDER_PATH/ckpts/ckpt.pt --n_steps 10000 &&
CUDA_VISIBLE_DEVICES="0" python evaluate_with_classifier.py --sample_path $UNLEARNED_FOLDER_PATH/0_adv_samples/ --label_of_dropped_class 0

echo "Adversarial attack complete!"