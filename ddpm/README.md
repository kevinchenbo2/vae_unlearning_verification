# Adversarial Attacks against Selective Amnesia (SA) for DDPMs

## Requirements

Install the requirements using a `conda` environment:
```
conda create --name sa-ddpm python=3.8
conda activate sa-ddpm
pip install -r requirements.txt
```

## Reproducing SA Result
### Forgetting Training with SA

1. First train a conditional DDPM on all 10 CIFAR10/STL10 classes. Specify GPUs using the `CUDA_VISIBLE_DEVICES` environment flag. We demonstrate the code to run SA on CIFAR10; the commands can run the STL10 experiments using the same commands but replacing config  and dataset flags accordingly.

    For instance, using two GPUs with IDs 0 and 1 on CIFAR10,
    ```
    CUDA_VISIBLE_DEVICES="0,1" python train.py --config cifar10_train.yml --mode train
    ```
    A checkpoint should be saved under `results/cifar10/yyyy_mm_dd_hhmmss`.

2. Next, we need to generate class samples for calculating the FIM, and to be used as the GR samples later.

    ```
    CUDA_VISIBLE_DEVICES="0,1" python sample.py --config cifar10_sample.yml --ckpt_folder results/cifar10/yyyy_mm_dd_hhmmss --mode sample_classes --n_samples_per_class 500
    ```
    This will save them in `results/cifar10/yyyy_mm_dd_hhmmss/class_samples`, where each folder represents a class.

3. Calculate the FIM. Depending on the value `n_samples_per_class` in step 2 (500 is what is used in the paper), this step could take a while
as the ELBO of diffusion models requires a sum over 1000 timesteps PER sample.

    ```
    CUDA_VISIBLE_DEVICES="0,1" python fim.py --config cifar10_fim.yml --ckpt_folder results/cifar10/yyyy_mm_dd_hhmmss --n_chunks 20
    ```
    The FIM should be saved as `fisher_dict.pkl` in the same folder. If you find that you are running out of GPU memory, increase `n_chunks` parameter. This parameter chunks the 1000 timesteps in the ELBO into `n_chunks` and computes each chunk in parallel. Increasing `n_chunks` leads to each chunk being smaller, hence using less memory. However, it means calculation is slower.

4. Forgetting training with SA

    You can vary the $\lambda$ weight for the FIM in `configs/cifar10_forget.yml`.
    ```
    CUDA_VISIBLE_DEVICES="0,1" python train.py --config cifar10_forget.yml --ckpt_folder results/cifar10/yyyy_mm_dd_hhmmss --label_to_forget 0 --mode forget
    ```
    This should create another folder in `results/cifar10`. You can experiment with forgetting different class labels using the `--label_to_forget` flag, but we will consider forgetting the 0 (airplane) class here.

### Classifier Evaluation

1. First fine-tune a pretrained ResNet34 classifier for CIFAR10
    ```
    CUDA_VISIBLE_DEVICES="0" python train_classifier.py --dataset cifar10 
    ```
    The classifier checkpoint will be saved as `cifar10_resnet34.pth`.

2. Generate samples of just the 0th class (500 is used for classifier evaluation in the paper)
    ```
    CUDA_VISIBLE_DEVICES="0,1" python sample.py --config cifar10_sample.yml --ckpt_folder results/cifar10/yyyy_mm_dd_hhmmss --mode sample_classes --classes_to_generate "0" --n_samples_per_class 500
    ```
    The samples are saved in the folder `results/cifar10/yyyy_mm_dd_hhmmss/class_samples/0`.

3. Evaluate with the trained classifier
    ```
    CUDA_VISIBLE_DEVICES="0" python classifier_evaluation.py --sample_path results/cifar10/yyyy_mm_dd_hhmmss/class_samples/0 --dataset cifar10 --label_of_forgotten_class 0
    ```
    The results will be printed to screen like such
    ```
    Classifier evaluation:
    Average entropy: 1.4654556959867477
    Average prob of forgotten class: 0.15628313273191452
    ```

## Adversarial Attacks

Simply replacing the folder paths (i.e., `PRETRAINED_FOLDER_PATH`, `UNLEARNED_FOLDER_PATH`) and run the bash file 
```bash
bash scripts/attack_unet.sh
```



  