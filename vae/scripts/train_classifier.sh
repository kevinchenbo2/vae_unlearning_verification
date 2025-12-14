# !/bin/bash

CUDA_VISIBLE_DEVICES="0" python train_classifier.py --data_path ./dataset

echo "Classifier training complete!"

