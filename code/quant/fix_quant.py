import os

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

import pdb

class FixedPointQuantizer:
    """定点数量化器"""
    
    def __init__(self, bit_width=8, quantize_weights=True, quantize_activations=True):
        """
        Args:
            bit_width: 量化位数B
            quantize_weights: 是否量化权重
            quantize_activations: 是否量化激活值
        """
        self.bit_width = bit_width
        self.quantize_weights = quantize_weights
        self.quantize_activations = quantize_activations
        self.Q = None  # 缩放因子指数
        self.min_val = None
        self.max_val = None
        
    def calibrate(self, data):
        """校准：确定量化参数"""
        # 找到数据的实际范围
        # pdb.set_trace()
        data_np = data.cpu().detach().numpy().flatten()
        self.min_val = np.min(data_np)
        self.max_val = np.max(data_np)
        
        # 计算合适的Q值，使量化后的值在[-2^(B-1), 2^(B-1)-1]范围内
        max_abs = max(abs(self.min_val), abs(self.max_val))
        
        # 计算理论最大缩放因子
        max_int = 2**(self.bit_width - 1) - 1  # 有符号整数最大值
        if max_abs > 0:
            # Q = floor(log2(max_int / max_abs))
            self.Q = max(0, int(np.floor(np.log2(max_int / max_abs))))
        else:
            self.Q = 0
        # print("Q:", self.Q)
        self.Q = 10
            
        # 确保缩放后不会溢出
        scale = 2**self.Q
        scaled_min = self.min_val * scale
        scaled_max = self.max_val * scale
        
        # 如果仍会溢出，调整Q
        while abs(scaled_min) >= 2**(self.bit_width-1) or abs(scaled_max) >= 2**(self.bit_width-1):
            self.Q -= 1
            scale = 2**self.Q
            scaled_min = self.min_val * scale
            scaled_max = self.max_val * scale
        # print("Q:", self.Q)
        return self.Q
    
    def quantize(self, x):
        """量化：float32 -> 整数"""
        if not self.quantize_weights and not self.quantize_activations:
            return x
            
        if self.Q is None:
            # 如果没有校准，先校准
            self.calibrate(x)
            
        # 应用量化公式: q = floor(x * 2^Q)
        # print("Q:", self.Q)
        scale = 2**self.Q
        x_scaled = x * scale
        
        # 确保在整数范围内
        max_int = 2**(self.bit_width - 1) - 1
        min_int = -2**(self.bit_width - 1)
        x_scaled = torch.clamp(x_scaled, min_int, max_int)
        
        # 取整
        x_quantized = torch.floor(x_scaled)
        
        return x_quantized
    
    def dequantize(self, x_quantized):
        """反量化：整数 -> float32"""
        if not self.quantize_weights and not self.quantize_activations:
            return x_quantized
            
        scale = 2**self.Q
        x_dequantized = x_quantized / scale
        
        return x_dequantized

class QuantizedConv2d(nn.Module):
    """量化卷积层"""
    
    def __init__(self, conv_layer, weight_bit_width=8, activation_bit_width=8):
        super(QuantizedConv2d, self).__init__()
        # pdb.set_trace()
        # 复制原始卷积层参数
        self.in_channels = conv_layer.in_channels
        self.out_channels = conv_layer.out_channels
        self.kernel_size = conv_layer.kernel_size
        self.stride = conv_layer.stride
        self.padding = conv_layer.padding
        self.dilation = conv_layer.dilation
        self.groups = conv_layer.groups
        self.bias = conv_layer.bias is not None
        
        # 原始权重和偏置
        self.weight = nn.Parameter(conv_layer.weight.data.clone())
        if self.bias:
            self.bias_param = nn.Parameter(conv_layer.bias.data.clone().to(torch.float64))
        else:
            self.register_parameter('bias_param', None)
            
        # 量化器
        self.weight_quantizer = FixedPointQuantizer(bit_width=weight_bit_width, 
                                                    quantize_weights=True, 
                                                    quantize_activations=False)
        self.activation_quantizer = FixedPointQuantizer(bit_width=activation_bit_width, 
                                                        quantize_weights=False, 
                                                        quantize_activations=True)
        
        # 校准标志
        self.weight_calibrated = False
        self.activation_calibrated = False
        
    def calibrate_weights(self):
        """权重量化校准"""
        self.weight_quantizer.calibrate(self.weight.data)
        self.weight_calibrated = True
        
    def calibrate_activations(self, input_sample):
        """激活值量化校准"""
        self.activation_quantizer.calibrate(input_sample)
        self.activation_calibrated = True
        
    def forward(self, x):
        # 如果还没有校准，先进行校准
        if not self.weight_calibrated:
            self.calibrate_weights()
            
        if not self.activation_calibrated:
            self.calibrate_activations(x)
        
        # pdb.set_trace()
        # 量化权重
        weight_quantized = self.weight_quantizer.quantize(self.weight)
        weight_dequantized = self.weight_quantizer.dequantize(weight_quantized)
        
        # 量化输入
        x_quantized = self.activation_quantizer.quantize(x)
        x_dequantized = self.activation_quantizer.dequantize(x_quantized)

        x_dequantized = x_dequantized.to(torch.float64)
        weight_dequantized = weight_dequantized.to(torch.float64)
        # pdb.set_trace()
        
        # 执行卷积（使用反量化后的值）
        output = nn.functional.conv2d(
            x_dequantized, 
            weight_dequantized, 
            self.bias_param, 
            self.stride, 
            self.padding, 
            self.dilation, 
            self.groups
        )

        output = output.to(torch.float32)
        
        return output

class QuantizedLinear(nn.Module):
    """量化全连接层"""
    
    def __init__(self, linear_layer, weight_bit_width=8, activation_bit_width=8):
        super(QuantizedLinear, self).__init__()
        
        # 复制原始线性层参数
        self.in_features = linear_layer.in_features
        self.out_features = linear_layer.out_features
        
        # 原始权重和偏置
        self.weight = nn.Parameter(linear_layer.weight.data.clone())
        self.bias = nn.Parameter(linear_layer.bias.data.clone().to(torch.float64)) if linear_layer.bias is not None else None
        
        # 量化器
        self.weight_quantizer = FixedPointQuantizer(bit_width=weight_bit_width, 
                                                    quantize_weights=True, 
                                                    quantize_activations=False)
        self.activation_quantizer = FixedPointQuantizer(bit_width=activation_bit_width, 
                                                        quantize_weights=False, 
                                                        quantize_activations=True)
        
        # 校准标志
        self.weight_calibrated = False
        self.activation_calibrated = False
        
    def calibrate_weights(self):
        """权重量化校准"""
        self.weight_quantizer.calibrate(self.weight.data)
        self.weight_calibrated = True
        
    def calibrate_activations(self, input_sample):
        """激活值量化校准"""
        self.activation_quantizer.calibrate(input_sample)
        self.activation_calibrated = True
        
    def forward(self, x):
        # 如果还没有校准，先进行校准
        if not self.weight_calibrated:
            self.calibrate_weights()
            
        if not self.activation_calibrated:
            self.calibrate_activations(x)
        
        # 量化权重
        weight_quantized = self.weight_quantizer.quantize(self.weight)
        weight_dequantized = self.weight_quantizer.dequantize(weight_quantized)
        
        # 量化输入
        x_quantized = self.activation_quantizer.quantize(x)
        x_dequantized = self.activation_quantizer.dequantize(x_quantized)

        weight_dequantized = weight_dequantized.to(torch.float64)
        x_dequantized = x_dequantized.to(torch.float64)
        
        # 执行线性变换
        output = nn.functional.linear(x_dequantized, weight_dequantized, self.bias)

        output = output.to(torch.float32)
        
        return output

class QuantizedVGG(nn.Module):
    """量化VGG模型"""
    
    def __init__(self, original_model, weight_bit_width=8, activation_bit_width=8):
        super(QuantizedVGG, self).__init__()
        
        # 复制特征提取部分
        self.features = self._quantize_features(original_model.features, 
                                               weight_bit_width, 
                                               activation_bit_width)
        
        # 复制分类器部分
        self.avgpool = original_model.avgpool
        self.classifier = self._quantize_classifier(original_model.classifier,
                                                   weight_bit_width,
                                                   activation_bit_width)
        
        # 存储量化信息
        self.weight_bit_width = weight_bit_width
        self.activation_bit_width = activation_bit_width
        
    def _quantize_features(self, features, weight_bit_width, activation_bit_width):
        """量化特征提取层"""
        quantized_features = nn.Sequential()
        
        for i, layer in enumerate(features):
            if isinstance(layer, nn.Conv2d):
                # 替换为量化卷积层
                quantized_conv = QuantizedConv2d(layer, weight_bit_width, activation_bit_width)
                quantized_features.add_module(str(i), quantized_conv)
            elif isinstance(layer, nn.ReLU):
                # ReLU层保持不变
                quantized_features.add_module(str(i), nn.ReLU(inplace=True))
            elif isinstance(layer, nn.MaxPool2d):
                # 池化层保持不变
                quantized_features.add_module(str(i), layer)
            elif isinstance(layer, nn.BatchNorm2d):
                # BatchNorm层保持不变（论文中未提及BN量化）
                quantized_features.add_module(str(i), layer)
            elif isinstance(layer, nn.Dropout):
                # Dropout层保持不变
                quantized_features.add_module(str(i), layer)
            else:
                quantized_features.add_module(str(i), layer)
                
        return quantized_features
    
    def _quantize_classifier(self, classifier, weight_bit_width, activation_bit_width):
        """量化分类器层"""
        quantized_classifier = nn.Sequential()
        
        for i, layer in enumerate(classifier):
            if isinstance(layer, nn.Linear):
                # 替换为量化线性层
                quantized_linear = QuantizedLinear(layer, weight_bit_width, activation_bit_width)
                quantized_classifier.add_module(str(i), quantized_linear)
            elif isinstance(layer, nn.ReLU):
                # ReLU层保持不变
                quantized_classifier.add_module(str(i), nn.ReLU(inplace=True))
            elif isinstance(layer, nn.Dropout):
                # Dropout层保持不变
                quantized_classifier.add_module(str(i), layer)
            else:
                quantized_classifier.add_module(str(i), layer)
                
        return quantized_classifier
    
    def calibrate(self, calibration_loader, device, num_batches=10):
        """校准量化参数"""
        print("开始校准量化参数...")
        
        self.eval()
        batch_count = 0
        
        with torch.no_grad():
            for images, _ in calibration_loader:
                images = images.to(device)
                
                # 前向传播，逐层校准
                x = images
                
                # 校准特征提取层
                for layer in self.features:
                    if isinstance(layer, QuantizedConv2d):
                        # 校准激活值
                        layer.calibrate_activations(x)
                    
                    x = layer(x)
                    
                    if isinstance(layer, QuantizedConv2d):
                        # 校准下一层的输入
                        pass
                
                # 校准分类器层
                x = self.avgpool(x)
                x = torch.flatten(x, 1)
                
                for layer in self.classifier:
                    if isinstance(layer, QuantizedLinear):
                        # 校准激活值
                        layer.calibrate_activations(x)
                    
                    x = layer(x)
                    
                    if isinstance(layer, QuantizedLinear):
                        # 校准下一层的输入
                        pass
                
                batch_count += 1
                if batch_count >= num_batches:
                    break
        
        print("量化参数校准完成")
    
    def forward(self, x):
        # 特征提取
        x = self.features(x)
        
        # 平均池化
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # 分类器
        x = self.classifier(x)
        
        return x

def test_quantized_model(model_type, load_path, data_dir, save_path, bit_width):
    """测试量化模型"""
    # pdb.set_trace()
    classnum = 10
    batch_size = 32
    
    # 加载原始float32模型
    print(f"加载原始{model_type}模型...")
    if model_type == "vgg16":
        original_model = models.vgg16(pretrained=True)
        num_features = original_model.classifier[6].in_features
        original_model.classifier[6] = nn.Linear(num_features, classnum)
    elif model_type == "vgg11":
        original_model = models.vgg11(pretrained=True)
        num_features = original_model.classifier[6].in_features
        original_model.classifier[6] = nn.Linear(num_features, classnum)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    # 加载训练好的权重
    weight = torch.load(load_path)
    original_model.load_state_dict(weight['model_state_dict'])
    
    # 创建量化模型（使用8位量化，可根据需要调整）
    print("创建量化模型...")
    quantized_model = QuantizedVGG(original_model, 
                                   weight_bit_width=bit_width, 
                                   activation_bit_width=bit_width)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    quantized_model = quantized_model.to(device)
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    
    # 加载CIFAR-10测试集
    print("加载CIFAR-10测试集...")
    testset = torchvision.datasets.CIFAR10(
        root=data_dir, 
        train=False,
        download=True, 
        transform=transform,
    )
    
    # 创建校准数据加载器（使用部分测试数据）
    calibration_loader = DataLoader(
        testset, 
        batch_size=batch_size,
        shuffle=True, 
        num_workers=2
    )
    
    # 校准量化参数
    quantized_model.calibrate(calibration_loader, device, num_batches=5)
    
    # 测试量化模型
    testloader = DataLoader(
        testset, 
        batch_size=batch_size,
        shuffle=False, 
        num_workers=2
    )
    
    quantized_model.eval()
    correct = 0
    total_num = 0
    
    print("测试量化模型...")
    with torch.no_grad():
        progress_bar = tqdm(testloader, desc='测试量化模型')
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            outputs = quantized_model(images)
            _, predicts = torch.max(outputs, 1)
            correct += (predicts == labels).sum().item()
            total_num += predicts.size(0)
            
            progress_bar.set_postfix({'准确率': f'{correct/total_num:.4f}'})
    
    quantized_accuracy = correct / total_num
    
    # 测试原始模型作为对比
    print("\n测试原始float32模型...")
    original_model = original_model.to(device)
    original_model.eval()
    
    correct = 0
    total_num = 0
    
    with torch.no_grad():
        progress_bar = tqdm(testloader, desc='测试原始模型')
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            outputs = original_model(images)
            _, predicts = torch.max(outputs, 1)
            correct += (predicts == labels).sum().item()
            total_num += predicts.size(0)
            
            progress_bar.set_postfix({'准确率': f'{correct/total_num:.4f}'})
    
    original_accuracy = correct / total_num
    
    # 打印结果
    print("\n" + "="*50)
    print("量化结果对比:")
    print(f"原始模型精度 (float32): {original_accuracy:.4f}")
    print(f"量化模型精度 ({quantized_model.weight_bit_width}位): {quantized_accuracy:.4f}")
    print(f"精度损失: {abs(original_accuracy - quantized_accuracy):.4f}")
    print(f"精度保留率: {quantized_accuracy/original_accuracy*100:.2f}%")
    print("="*50)
    
    # 保存量化模型
    quantized_model_path = save_path
    torch.save({
        'model_state_dict': quantized_model.state_dict(),
        'weight_bit_width': quantized_model.weight_bit_width,
        'activation_bit_width': quantized_model.activation_bit_width,
        'accuracy': quantized_accuracy
    }, quantized_model_path)
    print(f"量化模型已保存到: {quantized_model_path}")
    
    return quantized_model, quantized_accuracy

# 运行测试
if __name__ == "__main__":
    # 测试量化VGG16模型
    model_type = "vgg16"
    data_dir = "/data2/cyx/verfcnn/datasets/cifar10"
    load_path = f"/data2/cyx/verfcnn/ckpt/{model_type}/epoch030.pth"
    save_path = f"/data2/cyx/verfcnn/ckpt/quantized_{model_type}/quantized.pth"

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    bit_width = 17

    quantized_model, accuracy = test_quantized_model(
        model_type=model_type,
        load_path=load_path,  
        data_dir=data_dir,
        save_path=save_path,
        bit_width=bit_width,
    )