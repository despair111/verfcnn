import os

import torch
import torch.nn as nn
import torch.optim as optim  

import torchvision
import torchvision.transforms as transforms
import torchvision.models as models

import numpy as np

from torch.utils.data import DataLoader

from tqdm import tqdm

import pdb

def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def test(model=None, model_path=None):
    if model == None:
        pass
    
    batch_size = 32

    # 加载数据集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    testset = torchvision.datasets.CIFAR10(
        root=data_dir, 
        train=False,
        download=True, 
        transform=transform,
    )

    testloader = DataLoader(
        testset, 
        batch_size=batch_size,
        shuffle=True, 
        num_workers=2
    )

    correct = 0
    total_num = 0
    progress_bar = tqdm(testloader, desc=f'test') 

    for batch_idx, (images, labels) in enumerate(progress_bar):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicts = torch.max(outputs, 1)
        correct += (predicts == labels).sum().item()
        total_num += predicts.size(0)
        # pdb.set_trace()
    
    print("precise:", correct/total_num)

def test_only(model_type, data_dir, load_path):
    classnum = 10
    batch_size = 32

    # 模型定义
    if model_type == "vgg16":
        model = models.vgg16(pretrained=True)
        num_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_features, classnum)
    elif model_type == "vgg11":
        model = models.vgg11(pretrained=True)
        num_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_features, classnum)
    else:
        model = None 

    weight = torch.load(load_path) 
    model.load_state_dict(weight['model_state_dict'])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    testset = torchvision.datasets.CIFAR10(
        root=data_dir, 
        train=False,
        download=True, 
        transform=transform,
    )

    testloader = DataLoader(
        testset, 
        batch_size=batch_size,
        shuffle=True, 
        num_workers=2
    )

    correct = 0
    total_num = 0
    progress_bar = tqdm(testloader, desc=f'test') 

    for batch_idx, (images, labels) in enumerate(progress_bar):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicts = torch.max(outputs, 1)
        correct += (predicts == labels).sum().item()
        total_num += predicts.size(0)
        # pdb.set_trace()
    
    print("precise:", correct/total_num)


def train(model_type, data_dir, save_dir):
    # 参数设定
    batch_size = 32
    epoch_num = 30
    classnum = 10

    # 加载数据集
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    trainset = torchvision.datasets.CIFAR10(
        root=data_dir, 
        train=True,
        download=True, 
        transform=transform,
    )

    trainloader = DataLoader(
        trainset, 
        batch_size=batch_size,
        shuffle=True, 
        num_workers=2
    )

    # 模型定义
    if model_type == "vgg16":
        model = models.vgg16(pretrained=True)
        num_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_features, classnum)
    elif model_type == "vgg11":
        model = models.vgg11(pretrained=True)
        num_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_features, classnum)
    else:
        model = None

    model.train()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=0.0005)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoch_num)

    # 训练过程
    test(model, None)

    for epoch in range(epoch_num):
        total_loss = []

        progress_bar = tqdm(trainloader, desc=f'Epoch [{epoch+1:03d}/{epoch_num:03d}]', leave=True, ncols=100)  # 进度条宽度
        for batch_idx, (images, labels) in enumerate(progress_bar):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss.append(loss.item())
            avg_loss = sum(total_loss)/len(total_loss)
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{avg_loss:.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
            })
        
        test(model, None)

        save_path = os.path.join(save_dir, f"epoch{epoch+1:03d}.pth")
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'total_loss': total_loss,
        }, save_path)

        
        scheduler.step()


def model_detail(model_type, data_dir, load_path):
    classnum = 10
    batch_size = 1

    # 模型定义
    if model_type == "vgg16":
        model = models.vgg16(pretrained=True)
        num_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_features, classnum)
    elif model_type == "vgg11":
        model = models.vgg11(pretrained=True)
        num_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_features, classnum)
    else:
        model = None 
    # pdb.set_trace()

    weight = torch.load(load_path) 
    model.load_state_dict(weight['model_state_dict'])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    testset = torchvision.datasets.CIFAR10(
        root=data_dir, 
        train=False,
        download=True, 
        transform=transform,
    )

    testloader = DataLoader(
        testset, 
        batch_size=batch_size,
        shuffle=True, 
        num_workers=2
    )

    correct = 0
    total_num = 0
    progress_bar = tqdm(testloader, desc=f'test') 

    conv_idx = [0,2,5,7,10,12,14,17,19,21,24,26,28]
    for batch_idx, (images, labels) in enumerate(progress_bar):
        images, labels = images.to(device), labels.to(device)
        # outputs = model(images)
        tmp = images
        for i in range(30):
            tmp = model.features[i](tmp)
            if i in conv_idx:
                print(model.features[i], tmp.shape)
        pdb.set_trace()
        tmp = model.avgpool(tmp)
        for i in range(6):
            tmp = model.classifier(tmp)
        break
        # _, predicts = torch.max(outputs, 1)
        # correct += (predicts == labels).sum().item()
        # total_num += predicts.size(0)
        # pdb.set_trace()
    
    # print("precise:", correct/total_num)






if __name__ == "__main__":
    model_type = "vgg16"
    data_dir = "/data2/cyx/verfcnn/datasets/cifar10"
    save_dir = "/data2/cyx/verfcnn/ckpt"
    save_dir = os.path.join(save_dir, model_type)
    set_seed(42)

    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    # train(model_type, data_dir, save_dir)

    load_path = f"/data2/cyx/verfcnn/ckpt/{model_type}/epoch030.pth"
    test_only(model_type, data_dir, load_path)
    # model_detail(model_type, data_dir, load_path)
