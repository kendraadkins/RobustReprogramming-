import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

import torchvision
import torchvision.transforms as transforms

import os

import argparse
from models import *
from models.conv2d_learn import RobustLearnConv2d

import time
#from utils import progress_bar
import random
import numpy as np
import sys
import copy # added
import math #added
from torchvision.utils import save_image
from pathlib import Path
import torchvision.utils as vutils



#os.environ["CUDA_VISIBLE_DEVICES"] = "2"   #Emily Kisor original code

#pathing
# Path to CIFAR-10 dataset
data_path = "/anvil/scratch/x-ekisor/cs_480_project/data/cifar-10-python/"

# Path to checkpoint folder
checkpoint_path = "/anvil/scratch/x-ekisor/cs_480_project/scripts/Robustness-Reprogramming/checkpoint/"

log_path = "/anvil/scratch/x-ekisor/cs_480_project/scripts/Robustness-Reprogramming/log/"




# === FIX FOR ANVIL: NO GPU ALLOWED ===
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Emily Kisor disable CUDA selection
device = 'cpu'


randomSeed = 1
random.seed(randomSeed)  # python random seed
torch.manual_seed(randomSeed)  # pytorch random seed
np.random.seed(randomSeed)  # numpy random seed

time_str = time.strftime('%Y-%m-%d-%H-%M')


parser = argparse.ArgumentParser(description='ResNet')
parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
parser.add_argument('--epochs',type=int, default=100)

# attack
parser.add_argument('--budget', default=8, type=int)
parser.add_argument('--alpha', default=2, type=int)
parser.add_argument('--k', default=7, type=int)

# model

parser.add_argument('--norm',type=str, default='L12')
parser.add_argument('--beta',type=float, default=0.0)


parser.add_argument('--K',type=int, default=1)
parser.add_argument('--tiny',type=int, default=1)
parser.add_argument('--N',type=int, default=1)
parser.add_argument('--e',type=float, default=1e-3)
parser.add_argument('--start_robust',type=int, default=0)
parser.add_argument('--pretrain',type=int, default=1)
parser.add_argument('--paradigm',type=int, default=1) # 1 only train lambda, 2: train all the model parammeters

parser.add_argument('--resnet',type=int, default=18)

parser.add_argument('--batch_train',type=int, default=128)
parser.add_argument('--batch_test',type=int, default=100)





args = parser.parse_args()

    
if args.tiny:
    arch = f"tiny_resnet{args.resnet}_norm{args.norm}_beta{args.beta}_K{args.K}_e{args.e}_N{args.N}_start{args.start_robust}_iter{args.k}_paradigm{args.paradigm}"
else:
    arch = f"resnet{args.resnet}_norm{args.norm}_K{args.K}_e{args.e}_start{args.start_robust}"



#args.e =  math.log(args.e)

def load_params(args, model):
    i=0
    for module in model.modules():
        if isinstance(module, RobustLearnConv2d):

            if i >= args.start_robust:
                module.robust_sum.K = args.K
                module.robust_sum.norm = args.norm

                #module.robust_sum.beta = args.beta
                module.robust_sum.beta.data.fill_(args.beta)
                
                module.robust_sum.N = args.N
                module.robust_sum.epsilon = args.e
                
                print(f"Replace the {i}th layer!")
            i+=1
    print(f"Replace {i} layers.")
    return model



learning_rate = args.lr
epsilon = args.budget/255
k = args.k
alpha = args.alpha/255

#file_name = 'pgd_adv_train_adaptive'
file_name = 'pgd_adv_train_learn'

device = 'cuda' if torch.cuda.is_available() else 'cpu'

transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
])


train_dataset = torchvision.datasets.CIFAR10(root=data_path, train=True, download=False, transform=transform_train) #changed download to False because it exits in path above
test_dataset = torchvision.datasets.CIFAR10(root=data_path, train=False, download=False, transform=transform_test)

# Take first 5k samples for quick run, a limitation due to anvil
train_dataset = torch.utils.data.Subset(train_dataset, list(range(5000)))
test_dataset = torch.utils.data.Subset(test_dataset, list(range(1000)))



train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=args.batch_train,
    shuffle=True,
    num_workers=0   # changed to work better on anvil
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=args.batch_test,
    shuffle=False,
    num_workers=0   # changed to work better on anvil
)

#changed num workers to 0 to run better on anvil

#train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_train, shuffle=True, num_workers=4)
#test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_test, shuffle=False, num_workers=4)




class LinfPGDAttack(object):
    def __init__(self, model):
        self.model = model

    def perturb(self, x_natural, y):
        x = x_natural.detach()
        x = x + torch.zeros_like(x).uniform_(-epsilon, epsilon)
        for i in range(k):
            x.requires_grad_()
            with torch.enable_grad():
                logits = self.model(x)
                loss = F.cross_entropy(logits, y)
            grad = torch.autograd.grad(loss, [x])[0]
            x = x.detach() + alpha * torch.sign(grad.detach())
            x = torch.min(torch.max(x, x_natural - epsilon), x_natural + epsilon)
            x = torch.clamp(x, 0, 1)
        return x

def attack(x, y, model, adversary):
    model_copied = copy.deepcopy(model)
    model_copied.eval()
    adversary.model = model_copied
    adv = adversary.perturb(x, y)
    return adv

#net = ResNet18()
if args.tiny:
    if args.resnet == 10:
        net = TinyRobNetLearn10()
    elif args.resnet == 18:
        net = TinyRobNetLearn18()
    elif args.resnet == 34:
        net = TinyRobNetLearn34()

else:
    if args.resnet == 10:
        net = RobNetLearn10()
    elif args.resnet == 18:
        net = RobNetLearn18()
    elif args.resnet == 34:
        net = RobNetLearn34()
    


#net = torch.nn.DataParallel(net)

net = net.to(device)
cudnn.benchmark = True

# --- Load pretrained weights ONLY ---
if args.pretrain:
    ckpt_path = "/anvil/scratch/x-ekisor/cs_480_project/scripts/Robustness-Reprogramming/tinyresnet18_cifar10_model.t7"
    if os.path.exists(ckpt_path):
        print(f"Loading pretrained checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)  # safer
        net.load_state_dict(checkpoint['net'], strict=False)
    else:
        print(f"[WARNING] Pretrained checkpoint NOT FOUND at: {ckpt_path}")
        print("Continuing WITHOUT pretrained weights.")

# --- Load layer-specific params ---
net = load_params(args, net)

# --- Set up adversary, loss, optimizer ---
adversary = LinfPGDAttack(net)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9, weight_decay=0.0002)

# --- START EPOCH ---
start_epoch = 0  # always start fresh

    
net = load_params(args, net)


adversary = LinfPGDAttack(net)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9, weight_decay=0.0002)



def train(epoch):
    print('\n[ Train epoch: %d ]' % epoch)
    net.train()
    
    paradigm_name = {0: "baseline", 1: "reprogramming", 2: "adversarial"}[args.paradigm]
    
    #added - Save directory for training images 
    img_dir = Path("/anvil/scratch/x-ekisor/cs_480_project/scripts/Robustness-Reprogramming/results/train")
    img_dir.mkdir(parents=True, exist_ok=True)
    
    if args.paradigm == 1:
        for param in net.parameters():
            param.requires_grad = False
        
        for module in net.modules():
            #if isinstance(module, RobustConv2d):
            if isinstance(module, RobustLearnConv2d):
                module.robust_sum.beta.requires_grad = True
                
    train_loss = 0
    correct = 0
    total = 0
    
    sample_batch_idx = random.randint(0, len(train_loader)-1)

    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()

        adv = adversary.perturb(inputs, targets)
        adv_outputs = net(adv)
        loss = criterion(adv_outputs, targets)
        loss.backward()

        betas = []
        for module in net.modules():
            if isinstance(module, RobustLearnConv2d):
                betas.append(torch.sigmoid(module.robust_sum.beta.data).item())
        print(betas)

        optimizer.step()
        train_loss += loss.item()
        _, predicted = adv_outputs.max(1)

        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        #added - saves random images
        if batch_idx == sample_batch_idx:
            vutils.save_image(inputs.cpu()[:8], img_dir / f"{paradigm_name}_epoch{epoch}_benign.png")
            vutils.save_image(adv.cpu()[:8], img_dir / f"{paradigm_name}_epoch{epoch}_adv.png")
        
        if True:
            print(f'\nCurrent batch: {batch_idx+1}/{len(train_loader)}', flush=True)  # show total batches
            print('Current adversarial train accuracy:', str(predicted.eq(targets).sum().item() / targets.size(0)), flush=True)
            print('Current adversarial train loss:', loss.item(), flush=True)
            print('Total adversarial train accuracy:', 100. * correct / total, flush=True)
            print('Total adversarial train loss:', train_loss, flush=True)
            print("beta:",  [torch.sigmoid(module.robust_sum.beta).item() for module in net.modules() if isinstance(module, RobustLearnConv2d)], flush=True)

    print('\nTotal adversarial train accuarcy:', 100. * correct / total, flush=True)
    print('Total adversarial train loss:', train_loss, flush=True)
    
    return 100. * correct / total

def test(epoch):
    print('\n[ Test epoch: %d ]' % epoch)
    net.eval()
    
    paradigm_name = {0: "baseline", 1: "reprogramming", 2: "adversarial"}[args.paradigm]
    
    sample_batch_idx = random.randint(0, len(test_loader)-1)
    
    img_dir = Path("/anvil/scratch/x-ekisor/cs_480_project/scripts/Robustness-Reprogramming/results/test")
    img_dir.mkdir(parents=True, exist_ok=True)
    
    benign_loss = 0
    adv_loss = 0
    benign_correct = 0
    adv_correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            total += targets.size(0)

            outputs = net(inputs)
            loss = criterion(outputs, targets)
            benign_loss += loss.item()

            _, predicted = outputs.max(1)
            benign_correct += predicted.eq(targets).sum().item()
            
            
            adv = adversary.perturb(inputs, targets)
            adv_outputs = net(adv)
            loss = criterion(adv_outputs, targets)
            adv_loss += loss.item()
            
            _, predicted = adv_outputs.max(1)
            adv_correct += predicted.eq(targets).sum().item()
            
            if batch_idx == sample_batch_idx:
                vutils.save_image(inputs.cpu()[:8], img_dir / f"{paradigm_name}_epoch{epoch}_benign.png")
                vutils.save_image(adv.cpu()[:8], img_dir / f"{paradigm_name}_epoch{epoch}_adv.png")
            
            if batch_idx % 10 == 0:
                print(f'\nCurrent batch: {batch_idx+1}/{len(test_loader)}', flush = True)  # show total batches
                print('Current benign test accuracy:', str(predicted.eq(targets).sum().item() / targets.size(0)), flush=True)
                print('Current benign test loss:', loss.item(), flush=True)


    print('\nTotal benign test accuarcy:', 100. * benign_correct / total, flush=True)
    print('Total adversarial test Accuarcy:', 100. * adv_correct / total, flush=True)
    print('Total benign test loss:', benign_loss, flush=True)
    print('Total adversarial test loss:', adv_loss, flush=True)

    state = {'net': net.state_dict(),'acc': 100. * benign_correct / total, 'adv_acc': 100. * adv_correct / total, 'epoch': epoch}

    #os.makedirs(path+f'checkpoint/{file_name}/{arch}', exist_ok=True)
    
    #torch.save(state, path+f'checkpoint/{file_name}/{arch}/epoch{epoch}.t7')
    # Ensure the checkpoint directory exists
    save_dir = os.path.join(checkpoint_path, file_name, arch)
    os.makedirs(save_dir, exist_ok=True)

    # Save the model
    torch.save(state, os.path.join(save_dir, f'epoch{epoch}.t7'))
    print(f"Model saved to {os.path.join(save_dir, f'epoch{epoch}.t7')}", flush=True)

    print('Model Saved!', flush = True)
    return 100. * benign_correct / total, 100. * adv_correct / total


def adjust_learning_rate(optimizer, epoch):
    lr = learning_rate
    
    if args.resnet > 10:
        if epoch >= 50:
            lr /= 10
        if epoch >= 75:
            lr /= 10
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
    else:
        if epoch >= 100:
            lr /= 10
        if epoch >= 150:
            lr /= 10
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


#added this to make sure it logs and prints to terminal
class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", buffering=1)  # line buffering

    def write(self, message):
        self.terminal.write(message)
        self.terminal.flush()
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()




def main():
    print(args)
    train_accs, test_accs, test_acc_advs = [], [], []

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        print(f"\n=== Epoch {epoch + 1}/{args.epochs} ===")
        adjust_learning_rate(optimizer, epoch)

        train_acc = train(epoch)
        test_acc, test_acc_adv = test(epoch)

        train_accs.append(train_acc)
        test_accs.append(test_acc)
        test_acc_advs.append(test_acc_adv)

    print("train accs:", train_accs)
    print("test accs:", test_accs)
    print("test adv accs:", test_acc_advs)


if __name__ == '__main__':
    os.makedirs(os.path.join(log_path, file_name), exist_ok=True)
    log_file_path = os.path.join(log_path, file_name, f"{arch}_{time_str}.log")
    logger = Logger(log_file_path)
    sys.stdout = logger
    try:
        main()
    finally:
        if hasattr(logger, 'log') and not logger.log.closed:
            logger.log.close()

