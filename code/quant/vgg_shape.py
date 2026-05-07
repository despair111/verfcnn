import torch
import torch.nn as nn
from collections import OrderedDict

class VGG16Analyzer:
    def __init__(self, input_shape=(3, 1024, 1024)):
        self.input_shape = input_shape
        self.vgg16_layers = self._build_vgg16_layers()
        self.current_shape = input_shape
        self.layer_info = []
        
    def _build_vgg16_layers(self):
        """构建VGG16模型的所有层"""
        layers = OrderedDict()
        
        # Block 1
        layers['conv1_1'] = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        layers['relu1_1'] = nn.ReLU(inplace=True)
        layers['conv1_2'] = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        layers['relu1_2'] = nn.ReLU(inplace=True)
        layers['pool1'] = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 2
        layers['conv2_1'] = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        layers['relu2_1'] = nn.ReLU(inplace=True)
        layers['conv2_2'] = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        layers['relu2_2'] = nn.ReLU(inplace=True)
        layers['pool2'] = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 3
        layers['conv3_1'] = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        layers['relu3_1'] = nn.ReLU(inplace=True)
        layers['conv3_2'] = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        layers['relu3_2'] = nn.ReLU(inplace=True)
        layers['conv3_3'] = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        layers['relu3_3'] = nn.ReLU(inplace=True)
        layers['pool3'] = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 4
        layers['conv4_1'] = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        layers['relu4_1'] = nn.ReLU(inplace=True)
        layers['conv4_2'] = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        layers['relu4_2'] = nn.ReLU(inplace=True)
        layers['conv4_3'] = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        layers['relu4_3'] = nn.ReLU(inplace=True)
        layers['pool4'] = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 5
        layers['conv5_1'] = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        layers['relu5_1'] = nn.ReLU(inplace=True)
        layers['conv5_2'] = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        layers['relu5_2'] = nn.ReLU(inplace=True)
        layers['conv5_3'] = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        layers['relu5_3'] = nn.ReLU(inplace=True)
        layers['pool5'] = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers (通常的VGG16)
        layers['flatten'] = nn.Flatten()
        # 计算flatten后的维度
        with torch.no_grad():
            dummy_input = torch.randn(1, *self.input_shape)
            x = dummy_input
            for name, layer in layers.items():
                x = layer(x)
                if name == 'pool5':
                    break
            fc_input_features = x.view(1, -1).size(1)
        
        layers['fc6'] = nn.Linear(fc_input_features, 4096)
        layers['relu6'] = nn.ReLU(inplace=True)
        layers['dropout6'] = nn.Dropout(0.5)
        layers['fc7'] = nn.Linear(4096, 4096)
        layers['relu7'] = nn.ReLU(inplace=True)
        layers['dropout7'] = nn.Dropout(0.5)
        layers['fc8'] = nn.Linear(4096, 1000)  # 假设是1000类分类
        
        return layers
    
    def calculate_shape_after_layer(self, layer, input_shape):
        """计算经过某一层后的输出形状"""
        if isinstance(layer, nn.Conv2d):
            h_out = int((input_shape[1] + 2 * layer.padding[0] - layer.kernel_size[0]) / layer.stride[0] + 1)
            w_out = int((input_shape[2] + 2 * layer.padding[1] - layer.kernel_size[1]) / layer.stride[1] + 1)
            return (layer.out_channels, h_out, w_out)
        elif isinstance(layer, nn.MaxPool2d):
            h_out = int((input_shape[1] - layer.kernel_size) / layer.stride + 1)
            w_out = int((input_shape[2] - layer.kernel_size) / layer.stride + 1)
            return (input_shape[0], h_out, w_out)
        elif isinstance(layer, nn.Linear):
            return (layer.out_features,)
        elif isinstance(layer, nn.Flatten):
            # 计算展平后的维度
            return (input_shape[0] * input_shape[1] * input_shape[2],)
        elif isinstance(layer, (nn.ReLU, nn.Dropout)):
            # ReLU和Dropout不改变形状
            return input_shape
        else:
            return input_shape
    
    def get_layer_info(self, layer):
        """获取层的信息和参数数量"""
        layer_type = layer.__class__.__name__
        params = 0
        
        if isinstance(layer, nn.Conv2d):
            # 卷积层参数 = 输入通道×输出通道×k×k + 输出通道（偏置）
            params = layer.in_channels * layer.out_channels * layer.kernel_size[0] * layer.kernel_size[1]
            if layer.bias is not None:
                params += layer.out_channels
            info = f"Conv2d(in_channels={layer.in_channels}, out_channels={layer.out_channels}, " \
                   f"kernel_size={layer.kernel_size}, stride={layer.stride}, padding={layer.padding})"
            
        elif isinstance(layer, nn.Linear):
            # 全连接层参数 = 输入特征×输出特征 + 输出特征（偏置）
            params = layer.in_features * layer.out_features
            if layer.bias is not None:
                params += layer.out_features
            info = f"Linear(in_features={layer.in_features}, out_features={layer.out_features})"
            
        elif isinstance(layer, nn.MaxPool2d):
            info = f"MaxPool2d(kernel_size={layer.kernel_size}, stride={layer.stride})"
            
        elif isinstance(layer, nn.ReLU):
            info = f"ReLU(inplace={layer.inplace})"
            
        elif isinstance(layer, nn.Dropout):
            info = f"Dropout(p={layer.p})"
            
        elif isinstance(layer, nn.Flatten):
            info = "Flatten()"
            
        else:
            info = str(layer)
            
        return layer_type, info, params
    
    def analyze_layers(self):
        """逐层分析模型"""
        print("=" * 100)
        print("VGG16 模型逐层分析")
        print(f"输入形状: {self.input_shape}")
        print("=" * 100)
        
        total_params = 0
        dummy_input = torch.randn(1, *self.input_shape)
        x = dummy_input
        
        print(f"{'层名':<10} | {'层类型':<15} | {'参数数量':<15} | {'输入形状':<20} | {'输出形状':<20} | {'详细信息'}")
        print("-" * 100)
        
        for name, layer in self.vgg16_layers.items():
            # 获取层信息
            layer_type, layer_info, layer_params = self.get_layer_info(layer)
            total_params += layer_params
            
            # 计算输出形状
            output_shape = self.calculate_shape_after_layer(layer, self.current_shape)
            
            # 更新当前形状
            self.current_shape = output_shape
            
            # 实际运行验证
            with torch.no_grad():
                x = layer(x)
                actual_shape = tuple(x.shape[1:])  # 去掉batch维度
            
            print(f"{name:<10} | {layer_type:<15} | {layer_params:<15,} | {str(self.input_shape if name=='conv1_1' else self.layer_info[-1][3] if self.layer_info else self.input_shape):<20} | {str(actual_shape):<20} | {layer_info}")
            
            # 保存层信息
            self.layer_info.append((name, layer_type, layer_info, self.current_shape, layer_params))
            
            # 更新输入形状用于下一层
            if name.startswith(('conv', 'pool')):
                self.current_shape = actual_shape
        
        print("-" * 100)
        print(f"总参数量: {total_params:,}")
        print(f"最终输出形状: {actual_shape}")
        print("=" * 100)
        
        return self.layer_info
    
    def get_summary(self):
        """获取总结信息"""
        if not self.layer_info:
            self.analyze_layers()
        
        print("\n" + "=" * 60)
        print("VGG16 模型总结")
        print("=" * 60)
        
        # 分组显示
        blocks = {
            'Block1': ['conv1_1', 'relu1_1', 'conv1_2', 'relu1_2', 'pool1'],
            'Block2': ['conv2_1', 'relu2_1', 'conv2_2', 'relu2_2', 'pool2'],
            'Block3': ['conv3_1', 'relu3_1', 'conv3_2', 'relu3_2', 'conv3_3', 'relu3_3', 'pool3'],
            'Block4': ['conv4_1', 'relu4_1', 'conv4_2', 'relu4_2', 'conv4_3', 'relu4_3', 'pool4'],
            'Block5': ['conv5_1', 'relu5_1', 'conv5_2', 'relu5_2', 'conv5_3', 'relu5_3', 'pool5'],
            'FC Layers': ['flatten', 'fc6', 'relu6', 'dropout6', 'fc7', 'relu7', 'dropout7', 'fc8']
        }
        
        for block_name, layer_names in blocks.items():
            print(f"\n{block_name}:")
            for layer_name in layer_names:
                for info in self.layer_info:
                    if info[0] == layer_name:
                        print(f"  {layer_name:<10}: {info[1]:<15} -> {str(info[3]):<20} (Params: {info[4]:,})")
                        break

# 运行分析
if __name__ == "__main__":
    # 设置输入形状 (channels, height, width)
    input_shape = (3, 1024, 1024)
    
    # 创建分析器
    analyzer = VGG16Analyzer(input_shape)
    
    # 执行逐层分析
    layer_info = analyzer.analyze_layers()
    
    # 显示总结
    analyzer.get_summary()
    
    # 保存结果到文件
    print("\n将结果保存到文件 'vgg16_analysis.txt'...")
    import sys
    original_stdout = sys.stdout
    
    with open('vgg16_analysis.txt', 'w', encoding='utf-8') as f:
        sys.stdout = f
        analyzer.analyze_layers()
        analyzer.get_summary()
        sys.stdout = original_stdout
    
    print("分析完成！结果已保存到 vgg16_analysis.txt")