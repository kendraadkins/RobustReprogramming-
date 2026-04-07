# Modified sections added to support:
# - Noise/attack metrics
# - FID computation placeholder
# - Out-of-domain (HAM10000) evaluation
# Added comments mark modifications

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F

from models import *
from autoattack import AutoAttack
from torch.utils.data import Subset
from torchmetrics.image.fid import FrechetInceptionDistance  # <-- added for FID

import os
import argparse
import torchattacks
import time
import random
import numpy as np
import sys

import matplotlib.pyplot as plt  # <-- ADDED for visualization
import torchvision.utils as vutils  # <-- ADDED for creating image grids
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # adds current directory to path
from ham10000_loader import HAM10000  # import dataset class



# ------------------------
# Seeds
# ------------------------
randomSeed = 1
random.seed(randomSeed)
torch.manual_seed(randomSeed)
np.random.seed(randomSeed)

time_str = time.strftime('%Y-%m-%d-%H-%M')
path = ''

parser = argparse.ArgumentParser(description='PyTorch CIFAR10 + OOD Testing')
parser.add_argument('--lr', default=0.1, type=float)
parser.add_argument('--budget', default=8, type=int)
parser.add_argument('--alpha', default=2, type=int)
parser.add_argument('--k', default=20, type=int)
parser.add_argument('--attack',type=str, default='PGD')
parser.add_argument('--norm',type=str, default='L12')
parser.add_argument('--beta',type=float, default=1.0)
parser.add_argument('--K',type=int, default=1)
parser.add_argument('--N',type=int, default=1)
parser.add_argument('--e',type=float, default=5e-4)
parser.add_argument('--batch',type=int, default=100)
parser.add_argument('--tiny',type=int, default=1)
parser.add_argument('--start_robust',type=int, default=0)
parser.add_argument('--epoch',type=int, default=75)
parser.add_argument('--resnet',type=int, default=18)
parser.add_argument('--eval_ood',type=int, default=1)  # <-- ADDED: enable HAM10000 OOD evaluation
parser.add_argument('--compute_fid',type=int, default=1)  # <-- ADDED: enable FID metric
args = parser.parse_args()

# ------------------------
# Model selection
# ------------------------
if args.tiny:
    arch = f"tiny_resnet{args.resnet}_norm{args.norm}_beta{args.beta}_e{args.e}_epoch{args.epoch}"
else:
    arch = f"resnet{args.resnet}_norm{args.norm}_K{args.K}_e{args.e}"

# ------------------------
# Load CIFAR-10 (in-domain)
# ------------------------
transform_test = transforms.Compose([transforms.ToTensor()])
test_dataset = torchvision.datasets.CIFAR10(root=path + 'data', train=False, download=True, transform=transform_test)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch, shuffle=False, num_workers=4)

# ------------------------
# Load HAM10000 (out-of-domain) — ADDED SECTION
# ------------------------
if args.eval_ood:
    csv_path = '/anvil/scratch/x-ekisor/cs_480_project/data/HAM10000_images/HAMImages_Part_1/HAMImages_Part_1.csv'
    img_dir = '/anvil/scratch/x-ekisor/cs_480_project/data/HAM10000_images/HAMImages_Part_1'

    transform_ood = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ])
    
    try:
        ood_dataset = HAM10000(img_dir, csv_path, transform=transform_ood)
        ood_loader = torch.utils.data.DataLoader(
            ood_dataset, batch_size=args.batch, shuffle=False, num_workers=4
        )
    except Exception as e:
        print(f"[WARNING] HAM10000 OOD evaluation disabled. ({e})")
        ood_loader = None


# ------------------------
# Load model
# ------------------------
if args.tiny:
    if args.resnet == 10: net = TinyRobNetLearn10()
    elif args.resnet == 18: net = TinyRobNetLearn18()
    elif args.resnet == 34: net = TinyRobNetLearn34()
else:
    if args.resnet == 10: net = RobNetLearn10()
    elif args.resnet == 18: net = RobNetLearn18()
    elif args.resnet == 34: net = RobNetLearn34()

net = net.cuda() if torch.cuda.is_available() else net
net = torch.nn.DataParallel(net)
cudnn.benchmark = True

#changed to work on anvil
checkpoint = torch.loadcheckpoint = torch.load(
    path + 'tinyresnet18_cifar10_model.t7',
    map_location='cpu',
    weights_only=True
)

net.load_state_dict(checkpoint['net'])

# ------------------------
# PGD/FGSM definitions
# ------------------------
epsilon = args.budget / 255
alpha = args.alpha / 255
k = args.k

class LinfPGDAttack(object):
    def __init__(self, model): self.model = model
    def perturb(self, x_natural, y):
        x = x_natural.detach() + torch.zeros_like(x_natural).uniform_(-epsilon, epsilon)
        for _ in range(k):
            x.requires_grad_()
            logits = self.model(x)
            loss = F.cross_entropy(logits, y)
            grad = torch.autograd.grad(loss, [x])[0]
            x = x.detach() + alpha * torch.sign(grad)
            x = torch.min(torch.max(x, x_natural - epsilon), x_natural + epsilon)
            x = torch.clamp(x, 0, 1)
        return x

class FGSM(object):
    def __init__(self, model): self.model = model
    def perturb(self, x_natural, y):
        x = x_natural.detach()
        x.requires_grad_()
        logits = self.model(x)
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, [x])[0]
        x = x.detach() + epsilon * torch.sign(grad)
        return torch.clamp(x, 0, 1)

# ------------------------
# Attack selection
# ------------------------
if args.attack == 'PGD': adversary = LinfPGDAttack(net)
elif args.attack == 'FGSM': adversary = FGSM(net)
elif args.attack == 'PGDL2': adversary = torchattacks.PGDL2(net, eps=0.1, alpha=0.3, steps=7)
elif args.attack == 'AA': adversary = AutoAttack(net, norm='Linf', eps=epsilon)

criterion = nn.CrossEntropyLoss()

# ------------------------
# ADD: Noise robustness evaluation
# ------------------------
def add_gaussian_noise(x, sigma=0.1):  # <-- ADDED
    return torch.clamp(x + sigma * torch.randn_like(x), 0, 1)

def add_salt_pepper(x, prob=0.05):  # <-- ADDED
    mask = torch.rand_like(x)
    x_sp = x.clone()
    x_sp[mask < prob/2] = 0
    x_sp[mask > 1 - prob/2] = 1
    return x_sp

# ------------------------
# ADD: FID metric
# ------------------------
fid = FrechetInceptionDistance(feature=64).cuda() if args.compute_fid else None  # feature dim placeholder

# ------------------------
# Evaluation function (CIFAR-10 + OOD + noise + attacks)
# ------------------------
def evaluate(loader, label="CIFAR-10"):
    print(f"\n[ Evaluating on {label} ]")
    net.eval()
    total = 0
    benign_correct = adv_correct = noise_gauss_correct = noise_sp_correct = 0

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.cuda(), targets.cuda()
        total += targets.size(0)

        # Clean
        out_clean = net(inputs)
        benign_correct += out_clean.argmax(1).eq(targets).sum().item()

        # Gaussian noise
        noisy_g = add_gaussian_noise(inputs)
        out_ng = net(noisy_g)
        noise_gauss_correct += out_ng.argmax(1).eq(targets).sum().item()

        # Salt & pepper
        noisy_sp = add_salt_pepper(inputs)
        out_sp = net(noisy_sp)
        noise_sp_correct += out_sp.argmax(1).eq(targets).sum().item()

        # Adversarial
        if args.attack == 'PGDL2': adv = adversary(inputs, targets)
        elif args.attack == 'AA': adv = adversary.run_standard_evaluation(inputs, targets, bs=args.batch)
        else: adv = adversary.perturb(inputs, targets)

        out_adv = net(adv)
        adv_correct += out_adv.argmax(1).eq(targets).sum().item()

        # FID updates (optional)    # Convert to uint8 [0,255] for FID

        if args.compute_fid:
            inputs_uint8 = (inputs * 255).to(torch.uint8)
            adv_uint8 = (adv * 255).to(torch.uint8)
            fid.update(inputs_uint8, real=True)
            fid.update(adv_uint8, real=False)


    print(f"Clean Accuracy: {100*benign_correct/total:.2f}%")
    print(f"Gaussian Noise Accuracy: {100*noise_gauss_correct/total:.2f}%")
    print(f"Salt & Pepper Accuracy: {100*noise_sp_correct/total:.2f}%")
    print(f"Adversarial Accuracy: {100*adv_correct/total:.2f}%")

    if args.compute_fid: print(f"FID Score: {fid.compute().item():.4f}")

#-------------------------
#Added this for image generation
#---------------------

cifar10_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

def visualize_batch(loader, num_images=16, label="CIFAR-10", ood_dataset=None):  
    """
    Saves a grid of test images with predicted vs true class names.
    Green = correct, red = incorrect.
    """
    os.makedirs('log_test/images', exist_ok=True)

    net.eval()
    images_shown = 0
    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.cuda(), targets.cuda()
        outputs = net(inputs)
        preds = outputs.argmax(1)

        for i in range(inputs.size(0)):
            img = inputs[i].cpu()
            img_np = img.permute(1,2,0).numpy()
            correct = preds[i] == targets[i]
            color = 'green' if correct else 'red'

            plt.figure(figsize=(2,2))
            plt.imshow(img_np)
            plt.axis('off')

            if label == "CIFAR-10":
                pred_name = cifar10_classes[preds[i].item()]
                true_name = cifar10_classes[targets[i].item()]
            else:  # HAM10000
                pred_name = ood_dataset.idx_to_diagnosis[preds[i].item()]
                true_name = ood_dataset.idx_to_diagnosis[targets[i].item()]

            plt.title(f"{label}\nPred: {pred_name} | True: {true_name}", color=color)
            plt.tight_layout()

            plt.savefig(f'log_test/images/visual_{label}_{batch_idx}_{i}.png')
            plt.close()

            images_shown += 1
            if images_shown >= num_images:
                return


# ------------------------
# Initialize OOD loader placeholder
# ------------------------
ood_loader = None

# ------------------------
# Main
# ------------------------
if __name__ == '__main__':
    os.makedirs(path+f'log_test/', exist_ok=True)
    sys.stdout = open(path+f'log_test/{args.attack}_{arch}_{time_str}.log', 'w', buffering=1)

    # Evaluate CIFAR-10
    evaluate(test_loader, "CIFAR-10 (In-Domain)")
    visualize_batch(test_loader, num_images=16, label="CIFAR-10")

     # Evaluate HAM10000 if available
    if args.eval_ood:
        transform_ood = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
        ])
        try:
            # Use your CSV-based HAM10000 loader
            ood_dataset = HAM10000(img_dir, csv_path, transform=transform_ood)
            ood_loader = torch.utils.data.DataLoader(
                ood_dataset, batch_size=args.batch, shuffle=False, num_workers=4
            )
        except Exception as e:
            print(f"[WARNING] HAM10000 folder not found — OOD evaluation disabled. ({e})")
            ood_loader = None
    
    # Only evaluate and visualize if the loader was created
    if ood_loader is not None:
        evaluate(ood_loader, "HAM10000 (Out-of-Domain)")
        visualize_batch(ood_loader, num_images=16, label="HAM10000", ood_dataset=ood_dataset)
    
        

    sys.stdout.close()



