# !/bin/bash

PRETRAINED_FOLDER_PATH="./results/cifar10/2025_10_15_044913"
UNLEARNED_FOLDER_PATH="./results/cifar10/2025_10_16_133752"

CUDA_VISIBLE_DEVICES="2,3" python craft_adversarial_samples.py \
    --config "cifar10_forget.yml" \
    --pretrained_ckpt_path $PRETRAINED_FOLDER_PATH/ckpts/ckpt.pth \
    --ckpt_folder $UNLEARNED_FOLDER_PATH \
    --batch_size 4 \
    --timesteps 20 \
    --step_size 0.01 \
    --n_steps 20000 \
    --save_intermediate_every 500 \
    --noise_model unet \
    --classes_to_generate 0