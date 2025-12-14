import torch
import torchvision
import torch.nn.functional as F
import os
import torch.nn as nn
import argparse

# CIFAR-10 Classifier Model
class CIFAR10Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.dropout = nn.Dropout2d(0.25)
        self.fc1 = nn.Linear(256 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        # 32x32 -> 16x16
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        
        # 16x16 -> 8x8
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        
        # 8x8 -> 4x4
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)
        
        # 4x4 -> 2x2
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.max_pool2d(x, 2)
        
        x = x.view(-1, 256 * 2 * 2)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


def parse_args():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="./dataset", help="Path of CIFAR-10 dataset")
    parser.add_argument("--batch_size", type=int, default=64, help="Train batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--n_epochs", type=int, default=20, help='Number of epochs')
    parser.add_argument("--pretrained_model", type=str, default=None, help="Path to pretrained model checkpoint")
    parser.add_argument("--eval_only", action="store_true", help="Only evaluate pretrained model, don't train")
    parser.add_argument("--use_resnet", action="store_true", help="Use pretrained ResNet18 from torchvision instead of custom model")
    args = parser.parse_args()
    return args


def train(epoch):
    net.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data = data.to(device)
        target = target.to(device)
        optim.zero_grad()
        output = net(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optim.step()
        if batch_idx % log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
            epoch, batch_idx * len(data), len(train_loader.dataset),
            100. * batch_idx / len(train_loader), loss.item()))
    
        train_losses.append(loss.item())
        train_counter.append(
                (batch_idx*64) + ((epoch-1)*len(train_loader.dataset)))
    torch.save(net.state_dict(), './classifier_ckpts/model_cifar10.pt')
    
    
def test():
    net.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            target = target.to(device)
            output = net(data)
            test_loss += F.nll_loss(output, target, size_average=False).item()
            pred = output.data.max(1, keepdim=True)[1]
            correct += pred.eq(target.data.view_as(pred)).sum()
    test_loss /= len(test_loader.dataset)
    test_losses.append(test_loss)
    print('\nTest set: Avg. loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))
    

if __name__ == "__main__":
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args = parse_args()
    # some other training parameters
    batch_size_test = 1000
    log_interval = 100
    
    os.makedirs("./classifier_ckpts", exist_ok=True)

    # CIFAR-10 transforms
    transform_train = torchvision.transforms.Compose([
        torchvision.transforms.RandomCrop(32, padding=4),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    train_loader = torch.utils.data.DataLoader(
                    torchvision.datasets.CIFAR10(args.data_path, train=True, download=True,
                                                transform=transform_train),
                                                batch_size=args.batch_size, shuffle=True)

    test_loader = torch.utils.data.DataLoader(
                    torchvision.datasets.CIFAR10(args.data_path, train=False, download=True,
                                                transform=transform_test),
                                                batch_size=batch_size_test, shuffle=True)


    # Initialize model
    if args.use_resnet:
        print("Using pretrained ResNet18 from torchvision...")
        net = torchvision.models.resnet18(pretrained=True)
        
        # Modify the final layer for CIFAR-10 (10 classes)
        net.fc = nn.Linear(net.fc.in_features, 10)
        net = net.to(device)
        
        # Create a wrapper to make it compatible with our training loop
        class ResNetWrapper(nn.Module):
            def __init__(self, resnet):
                super().__init__()
                self.resnet = resnet
            def forward(self, x):
                return F.log_softmax(self.resnet(x), dim=1)
        net = ResNetWrapper(net)
        
    else:
        net = CIFAR10Classifier().to(device)
        # Load custom pretrained model if specified
        if args.pretrained_model:
            if os.path.exists(args.pretrained_model):
                print(f"Loading pretrained model from {args.pretrained_model}")
                net.load_state_dict(torch.load(args.pretrained_model, map_location=device))
                print("Pretrained model loaded successfully!")
            else:
                print(f"Warning: Pretrained model path {args.pretrained_model} does not exist!")
                print("Training from scratch...")
    
    optim = torch.optim.Adam(net.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=5, gamma=0.1)

    train_losses = []
    train_counter = []
    test_losses = []
    test_counter = [i*len(train_loader.dataset) for i in range(args.n_epochs + 1)]
    
    # Evaluation only mode
    if args.eval_only:
        print("Evaluation mode - testing pretrained model...")
        test()
        print("Evaluation complete!")
    else:
        print("Starting training...")
        for epoch in range(1, args.n_epochs + 1):
            train(epoch)
            scheduler.step()
            test()
        