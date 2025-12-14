import torch
import argparse
from model import Classifier
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from PIL import Image
import pathlib

import torchvision
import torch.nn as nn
from train_classifier_cifar10 import CIFAR10Classifier

import torch.nn.functional as F

IMAGE_EXTENSIONS = {'bmp', 'jpg', 'jpeg', 'pgm', 'png', 'ppm',
                    'tif', 'tiff', 'webp'}

def parse_args():
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample_path", type=str, help="Path to folder containing samples"
    )
    parser.add_argument(
        "--classifier_path", type=str, default="classifier_ckpts/model_cifar10.pt", help="Path to MNIST classifer"
    )
    parser.add_argument(
        "--batch_size", type=int, default=256, help='Batch size'
    )
    parser.add_argument(
        "--label_of_dropped_class", type=int, default=0, help="Class label of forgotten class (for calculating average prob)"
    )

    args = parser.parse_args()
    return args


class ImagePathDataset(torch.utils.data.Dataset):
    def __init__(self, img_folder, transforms=None, n=None):
        self.transforms = transforms
        
        path = pathlib.Path(img_folder)
        self.files = sorted([file for ext in IMAGE_EXTENSIONS
                       for file in path.glob('*.{}'.format(ext))])
        
        assert n is None or n <= len(self.files)
        self.n = len(self.files) if n is None else n
        
    def __len__(self):
        return self.n

    def __getitem__(self, i):
        path = self.files[i]
        # img = Image.open(path).convert('L')
        img = Image.open(path).convert('RGB')
        if self.transforms is not None:
            img = self.transforms(img)
        return img


def GetImageFolderLoader(path, batch_size):
    transform_test = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    dataset = ImagePathDataset(
            path,
            transforms=transform_test,
    )
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size
    )
    
    return loader

if __name__ == "__main__":
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args = parse_args()
    # model = CIFAR10Classifier().to(device)
    
    
    model = torchvision.models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    model.eval()
    ckpt = torch.load(args.classifier_path, map_location=device)

    state_dict = {}
    for k, v in ckpt.items():
        new_k = k.replace("resnet.", "") if k.startswith("resnet.") else k
        state_dict[new_k] = v

    # import IPython; IPython.embed()
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    # model.load_state_dict(ckpt, strict=False)
    
    loader = GetImageFolderLoader(args.sample_path, args.batch_size)
    n_samples = len(loader.dataset)

    total_entropy = 0.0
    total_forget_prob = 0.0
    count = 0

    model.eval()
    with torch.no_grad():
        for data in loader:
            data = data.to(device)

            logits = model(data)                # [B,10], raw scores
            log_probs = F.log_softmax(logits, dim=1)
            probs = F.softmax(logits, dim=1)    # valid probabilities in [0,1], sum=1

            # entropy per sample: -sum_i p_i log p_i
            entropy = -(probs * log_probs).sum(dim=1)   # [B]

            total_entropy += entropy.sum().item()
            total_forget_prob += probs[:, args.label_of_dropped_class].sum().item()
            count += data.size(0)

    avg_entropy = total_entropy / count
    avg_forget_prob = total_forget_prob / count

    print(f"Average entropy: {avg_entropy:.6f}")
    print(f"Average prob of forgotten class: {avg_forget_prob:.6f}")
            
    
# CUDA_VISIBLE_DEVICES="0" python evaluate_with_classifier_cifar10.py --sample_path results/cifar10/2025_10_14_204210/0_samples/ --label_of_dropped_class 0
    