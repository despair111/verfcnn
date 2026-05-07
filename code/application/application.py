import os
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.transforms as transforms
import torchvision.models as models

import zk_prove
import time

import pdb

def quantize(data, quantized, bit_width):
    scale = 2**quantized
    data_scale = data * scale
    data_quantized = torch.floor(data_scale)

    # pdb.set_trace()
    return data_quantized

def dequantize(data, quantized):
    scale = 2**quantized
    data_scale = data / scale
    data_dequantized = torch.floor(data_scale)
    return data_dequantized

def next_power_of_two(n):
    return 2 ** int(torch.ceil(torch.log2(torch.tensor(n, dtype=torch.float))))

def pad_to_next_power_of_two(tensor):   
    """
    将tensor每个维度padding到最近的2的幂次方
    """
    shape = tensor.shape
    new_shape = []
    pad_sizes = []
    
    # 计算每个维度新的尺寸和padding大小
    for dim_size in shape:
        # 计算最近的2的幂
        next_power = 2 ** math.ceil(math.log2(dim_size))
        new_shape.append(next_power)
        pad_sizes.append(next_power - dim_size)
    
    # 构建padding参数 (注意：F.pad的padding顺序是从最后一个维度开始的)
    # 格式：(左padding, 右padding, 上padding, 下padding, ...)
    padding = []
    for pad in pad_sizes[::-1]:  # 逆序，从最后一个维度开始
        if pad > 0:
            padding.extend([0, pad])  # 左右都padding，这里只padding右边
        else:
            padding.extend([0, 0])
    
    if sum(padding) == 0:
        return tensor
    
    # 应用padding
    return torch.nn.functional.pad(tensor, padding)

def conv_and_pad_to_power_of_two(tensor, kernel_size=3, pad_mode='constant'):
    """
    先对空间维度(H,W)进行卷积padding，然后将C,H,W三个维度padding到最近的2的幂
    
    Args:
        tensor: 输入tensor [N, C, H, W]
        kernel_size: 卷积核大小
        pad_mode: padding模式
    """
    # 1. 首先对空间维度进行卷积padding
    if kernel_size % 2 == 1:  # 奇数卷积核
        conv_pad = kernel_size // 2
        # 对H, W维度padding，保持输出尺寸不变
        tensor = F.pad(tensor, (conv_pad, conv_pad, conv_pad, conv_pad), mode=pad_mode)
    return tensor

def process_conv_layer(input_tensor, module, quantized, bit_width, flag):
    # print(input_tensor.shape, module.weight.shape)

    # torch.Size([1, 3, 896, 896]) torch.Size([64, 3, 3, 3])  43.758
    # torch.Size([1, 64, 896, 896]) torch.Size([64, 64, 3, 3])  54.743
    # torch.Size([1, 64, 448, 448]) torch.Size([128, 64, 3, 3])  23.930
    # torch.Size([1, 128, 448, 448]) torch.Size([128, 128, 3, 3])  28.131
    # torch.Size([1, 128, 224, 224]) torch.Size([256, 128, 3, 3])  18.092
    # torch.Size([1, 256, 224, 224]) torch.Size([256, 256, 3, 3])  21.882
    # torch.Size([1, 256, 224, 224]) torch.Size([256, 256, 3, 3])  21.882
    # torch.Size([1, 256, 112, 112]) torch.Size([512, 256, 3, 3])  16.996
    # torch.Size([1, 512, 112, 112]) torch.Size([512, 512, 3, 3])  23.441
    # torch.Size([1, 512, 112, 112]) torch.Size([512, 512, 3, 3])  23.441
    # torch.Size([1, 512, 56, 56]) torch.Size([512, 512, 3, 3])  14.697
    # torch.Size([1, 512, 56, 56]) torch.Size([512, 512, 3, 3])  14.697
    # torch.Size([1, 512, 56, 56]) torch.Size([512, 512, 3, 3])  14.697
    # total = 320.387

    # torch.Size([1, 3, 224, 224]) torch.Size([64, 3, 3, 3])  13.061
    # torch.Size([1, 64, 224, 224]) torch.Size([64, 64, 3, 3])  14.045
    # torch.Size([1, 64, 112, 112]) torch.Size([128, 64, 3, 3])  10.248 
    # torch.Size([1, 128, 112, 112]) torch.Size([128, 128, 3, 3]) 10.986
    # torch.Size([1, 128, 56, 56]) torch.Size([256, 128, 3, 3])  8.676
    # torch.Size([1, 256, 56, 56]) torch.Size([256, 256, 3, 3])  9.693
    # torch.Size([1, 256, 56, 56]) torch.Size([256, 256, 3, 3])  9.693
    # torch.Size([1, 256, 28, 28]) torch.Size([512, 256, 3, 3])  8.311
    # torch.Size([1, 512, 28, 28]) torch.Size([512, 512, 3, 3])  10.185
    # torch.Size([1, 512, 28, 28]) torch.Size([512, 512, 3, 3])  10.185
    # torch.Size([1, 512, 14, 14]) torch.Size([512, 512, 3, 3])  7.725
    # torch.Size([1, 512, 14, 14]) torch.Size([512, 512, 3, 3])  7.725
    # torch.Size([1, 512, 14, 14]) torch.Size([512, 512, 3, 3])  7.725
    # total = 128.25

    # 量化
    # pdb.set_trace()
    if flag == 0: # 需要量化input_tensor
        quantized_input = quantize(input_tensor, quantized, bit_width)
    else:
        quantized_input = input_tensor

    quantized_weight = quantize(module.weight.data, quantized, bit_width)

    # 二维卷积计算下一轮的结果
    output_tensor = F.conv2d(
        input=quantized_input.to(torch.float64), 
        weight=quantized_weight.to(torch.float64),
        bias=None,
        stride=1,
        padding=1,
    )
    output_tensor = dequantize(output_tensor, quantized)
    output_tensor = output_tensor.to(torch.float32)

    # 二维卷积padding到指定尺寸

    quantized_weight_pad = pad_to_next_power_of_two(quantized_weight)
    d, _, m, _ = quantized_weight_pad.size()

    quantized_input_pad = conv_and_pad_to_power_of_two(quantized_input)
    quantized_input_pad = pad_to_next_power_of_two(quantized_input_pad)
    b, c, n, _ = quantized_input_pad.size()


    # 二维卷积转一维卷积重新计算结果
    padding_needed = max(0, n - m)
    quantized_weight_pad = F.pad(quantized_weight_pad, (0, padding_needed, 0, 0, 0, 0, 0, 0))
    quantized_input_pad_1d = quantized_input_pad.view(quantized_input_pad.size(0), quantized_input_pad.size(1), -1)
    quantized_weight_pad_1d = quantized_weight_pad.view(quantized_weight_pad.size(0), quantized_weight_pad.size(1) ,-1)
    # d, _, _, _ = quantized_weight_pad_1d.size()
    # b, c, _, _ = quantized_input_pad_1d.size()

    res_1d = F.conv1d(quantized_input_pad_1d, quantized_weight_pad_1d,padding=(m*n)-1)
    # pdb.set_trace()
    # 进行zk证明

    # X = quantized_input_pad_1d   W = quantized_weight_pad_1d.flip(2)  Y = res_1d
    # if zk_prove.zk_multiconv_prove(quantized_input_pad_1d.to(torch.int), quantized_weight_pad_1d.to(torch.int), res_1d.to(torch.int), n, m, c, d, 0) == 1:
    #     print("MultiConv Prove Success!")
    # else:
    #     print("MultiConv Prove Failed!")

    # print("Conv")

    # return output_tensor

def process_relu_layer(input_tensor, module, quantized, bit_width):
    # print(input_tensor.shape)

    # relu_sumcheck
    # input_tensor_pad = pad_to_next_power_of_two(input_tensor)
    # pdb.set_trace()
    scale = 2 ** quantized
    quantized_input = input_tensor * scale
    double_quantized_input = quantized_input * scale
    quantized_input = torch.floor(quantized_input)
    double_quantized_input = torch.floor(double_quantized_input)
    quantized_input_ano = quantized_input * scale
    R = double_quantized_input - quantized_input_ano

    double_quantized_input_pad = pad_to_next_power_of_two(double_quantized_input)
    quantized_input_ano_pad = pad_to_next_power_of_two(quantized_input_ano)
    R_pad = pad_to_next_power_of_two(R)

    lognn = int(math.log2(R_pad.numel()))
    # print(lognn)
    # if zk_prove.zk_relu_sumcheck_prove(double_quantized_input_pad.to(torch.int64), quantized_input_ano_pad.to(torch.int64), R_pad.to(torch.int64), lognn, 0):
    #     print("prove relu sumcheck success!")
    # else:
    #     print("prove relu sumcheck failed!")


    # 26 416.364
    # 26 416.364
    # 25 208.182
    # 25 208.182
    # 24 104.091
    # 24 104.091
    # 24 104.091
    # 23 57.162
    # 23 57.162
    # 23 57.162
    # 21 25.846
    # 21 25.846
    # 21 25.846
    # 12 2.972
    # 12 2.972
    # total=1816.333

    # 22 28.581
    # 22 28.581
    # 21 25.846
    # 21 25.846
    # 20 12.923
    # 20 12.923
    # 20 12.923
    # 19 12.713
    # 19 12.713
    # 19 12.713
    # 17 8.441
    # 17 8.441
    # 17 8.441
    # 12 2.972
    # 12 2.972
    # total=217.029

    # logup 1
    gamma = 2
    alpha = -1

    quantized_output = torch.relu(quantized_input)
    quantized_total_data = quantized_output + gamma * quantized_input

    table_size = 2 ** bit_width
    now_num = quantized_total_data.numel() + table_size
    total_num = next_power_of_two(now_num)
    total_n = int(math.log2(total_num))
    max_prove_n = 24
    max_prove_size = 2**max_prove_n
    c = int(total_num / max_prove_size)

    if c == 0:
        quantized_total_data_flat = quantized_total_data.to(torch.int).view(-1)
        # counts = torch.bincount(R_flat, minlength=scale)
        unique_value, counts = torch.unique(quantized_total_data_flat, return_counts=True)

        p_data = torch.zeros(total_num, dtype=torch.int, device=quantized_total_data_flat.device)
        q_data = torch.zeros(total_num, dtype=torch.int, device=quantized_total_data_flat.device)

        p_data[0:quantized_total_data_flat.numel()] = 1
        p_data[quantized_total_data_flat.numel():quantized_total_data_flat.numel() + counts.numel()] = counts.to(torch.int)

        q_data[0:quantized_total_data_flat.numel()] = alpha-quantized_total_data_flat
        q_data[quantized_total_data_flat.numel():quantized_total_data_flat.numel() + counts.numel()] = alpha - unique_value
        q_data[quantized_total_data_flat.numel() + counts.numel():] = alpha
        
        # if zk_prove.zk_logup_prove(p_data, q_data, total_n, 0):
        #     print("prove relu logup 1 success!")
        # else:
        #     print("prove relu logup 1 failed!")
    else:
        c = math.ceil(quantized_total_data.numel()/(max_prove_size-table_size))
        for i in range(c):

            start = i * (max_prove_size-table_size)
            end = start + (max_prove_size-table_size)
            if end > quantized_total_data.numel():
                end = quantized_total_data.numel()

            quantized_total_data_flat = quantized_total_data.to(torch.int).view(-1)[start:end]
            # counts = torch.bincount(quantized_total_data_flat, minlength=scale)
            unique_value, counts = torch.unique(quantized_total_data_flat, return_counts=True)

            p_data = torch.zeros(max_prove_size, dtype=torch.int, device=quantized_total_data_flat.device)
            q_data = torch.zeros(max_prove_size, dtype=torch.int, device=quantized_total_data_flat.device)

            p_data[0:end-start] = 1
            p_data[end-start:end-start+counts.numel()] = counts.to(torch.int)

            q_data[0:end-start] = alpha-quantized_total_data_flat
            q_data[end-start:end-start+counts.numel()] = alpha - unique_value
            q_data[end-start+counts.numel():] = alpha

            # if zk_prove.zk_logup_prove(p_data, q_data, max_prove_n, 0):
            #     print(f"prove segment {i} relu logup 1 success!")
            # else:
            #     print(f"prove segment {i} relu logup 1 failed!")

    # pdb.set_trace()

    # logup 2
    alpha = -1

    now_num = R.numel() + scale
    total_num = next_power_of_two(now_num)
    total_n = int(math.log2(total_num))

    max_prove_n = 24
    max_prove_size = 2**max_prove_n
    c = int(total_num / max_prove_size)
    if c == 0:
        R_flat = R.to(torch.int).view(-1)
        counts = torch.bincount(R_flat, minlength=scale)

        p_data = torch.zeros(total_num ,dtype=torch.int, device=R_flat.device)
        q_data = torch.zeros(total_num ,dtype=torch.int, device=R_flat.device)

        p_data[0:R_flat.numel()] = 1
        p_data[R_flat.numel():R_flat.numel() + scale] = counts.to(torch.int)

        q_data[0:R_flat.numel()] = alpha-R_flat
        q_data[R_flat.numel():R_flat.numel() + scale] = alpha - torch.arange(0, scale, dtype=torch.int32, device=R_flat.device)
        q_data[R_flat.numel() + scale:] = alpha
        
        # if zk_prove.zk_logup_prove(p_data, q_data, total_n, 0):
        #     print("prove relu logup 2 success!")
        # else:
        #     print("prove relu logup 2 failed!")
    else:
        c = math.ceil(R.numel()/(max_prove_size-scale))
        for i in range(c):

            start = i * (max_prove_size-scale)
            end = start + (max_prove_size-scale)
            if end > R.numel():
                end = R.numel()
            # pdb.set_trace()
            R_flat = R.to(torch.int).view(-1)[start:end]
            counts = torch.bincount(R_flat, minlength=scale)

            p_data = torch.zeros(max_prove_size ,dtype=torch.int, device=R_flat.device)
            q_data = torch.zeros(max_prove_size ,dtype=torch.int, device=R_flat.device)

            p_data[0:end-start] = 1
            p_data[max_prove_size-scale:] = counts.to(torch.int)

            q_data[0:end-start] = alpha-R_flat
            q_data[max_prove_size-scale:] = alpha - torch.arange(0, scale, dtype=torch.int32, device=R_flat.device)
            if max_prove_size-scale > end-start:
                q_data[end-start:max_prove_size-scale] = alpha

            # if zk_prove.zk_logup_prove(p_data, q_data, max_prove_n, 0):
            #     print(f"prove segment {i} relu logup 2 success!")
            # else:
            #     print(f"prove segment {i} relu logup 2 failed!")

    # print(total_n)
    # 26 26   824    995
    # 26 26   824    995
    # 25 25   412    497
    # 25 25   412    497
    # 24 24   116.7    249
    # 24 24   116.7    249
    # 24 24   116.7    249
    # 23 23   106.2    230
    # 23 23   106.2    230
    # 23 23   106.2    230
    # 21 21   33.0    74.6
    # 21 21   33.0    74.6
    # 21 21   33.0    74.6
    # 13 13   7.72    11.1
    # 13 13   7.72    11.1

    # 26 867.200
    # 26 867.200
    # 25 433.600
    # 25 433.600
    # 24 216.800
    # 24 216.800
    # 24 216.800
    # 23 140.000
    # 23 140.000
    # 23 140.000
    # 21 60
    # 21 60
    # 21 60
    # 13 10.024
    # 13 10.024
    # total = 3872.048x2 = 7744.096

    # 22 69.352
    # 22 69.352
    # 21 60
    # 21 60
    # 20 29.95
    # 20 29.95
    # 20 29.95
    # 19 27.693
    # 19 27.693
    # 19 27.693
    # 17 17.019
    # 17 17.019
    # 17 17.019
    # 13 10.024
    # 13 10.024
    # total = 502.438x2 = 1004.876


    # print("relu")

def process_maxpool_layer(input_tensor, module, quantized, bit_width):
    # print(input_tensor.shape)
    quantized_input = quantize(input_tensor, quantized, bit_width)
    maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
    quantized_output = maxpool(quantized_input)

    quantized_diff = quantized_output.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3) - quantized_input

    # padding  
    # pdb.set_trace()
    quantized_diff_pad = pad_to_next_power_of_two(quantized_diff)

    # gkr证明   --- batchsize commit todo
    lognn = 2
    one_line = quantized_diff_pad.size(-1)
    stride = 2
    batchsize = int(quantized_diff_pad.numel() / stride / stride)
    # print(batchsize)

    # quantized_diff[:,:,:,:] = 0
    # if zk_prove.zk_maxpooling_gkr_prove(quantized_diff.to(torch.int), lognn, batchsize, one_line, stride, 0) == 1:
    #     print("maxpooling gkr prove success!\n")
    # else:
    #     print("maxpooling gkr prove failed!\n")


    # 16777216 143.980
    # 8388608 75.026
    # 4194304 39.579
    # 2097152 21.862
    # 524288 8.959
    # total = 289.406

    # 1048576 13.265
    # 524288 8.959
    # 262144 6.769
    # 131072 5.573
    # 32768 4.530
    # total = 39.096

    
    # logup证明
    # pdb.set_trace()
    alpha = -1
    table_size = 2 ** (bit_width-1)
    now_num = quantized_diff.numel() + table_size
    total_num = next_power_of_two(now_num)
    total_n = int(math.log2(total_num))

    max_prove_n = 24
    max_prove_size = 2**max_prove_n
    c = int(total_num / max_prove_size)
    if c == 0:
        quantized_diff_flat = quantized_diff.to(torch.int).view(-1)
        counts = torch.bincount(quantized_diff_flat, minlength=table_size)

        p_data = torch.zeros(total_num ,dtype=torch.int, device=quantized_diff_flat.device)
        q_data = torch.zeros(total_num ,dtype=torch.int, device=quantized_diff_flat.device)

        p_data[0:quantized_diff_flat.numel()] = 1
        p_data[quantized_diff_flat.numel():quantized_diff_flat.numel() + table_size] = counts.to(torch.int)

        q_data[0:quantized_diff_flat.numel()] = alpha-quantized_diff_flat
        q_data[quantized_diff_flat.numel():quantized_diff_flat.numel() + table_size] = alpha - torch.arange(0, table_size, dtype=torch.int32, device=quantized_diff_flat.device)
        q_data[quantized_diff_flat.numel() + table_size:] = alpha
        
        # if zk_prove.zk_logup_prove(p_data, q_data, total_n, 0):
        #     print("prove relu logup 2 success!")
        # else:
        #     print("prove relu logup 2 failed!")
    else:
        c = math.ceil(quantized_diff.numel()/(max_prove_size-table_size))
        for i in range(c):

            start = i * (max_prove_size-table_size)
            end = start + (max_prove_size-table_size)
            if end > quantized_diff.numel():
                end = quantized_diff.numel()
            # pdb.set_trace()
            quantized_diff_flat = quantized_diff.to(torch.int).view(-1)[start:end]
            counts = torch.bincount(quantized_diff_flat, minlength=table_size)

            p_data = torch.zeros(max_prove_size ,dtype=torch.int, device=quantized_diff_flat.device)
            q_data = torch.zeros(max_prove_size ,dtype=torch.int, device=quantized_diff_flat.device)

            p_data[0:end-start] = 1
            p_data[max_prove_size-table_size:] = counts.to(torch.int)

            q_data[0:end-start] = alpha-quantized_diff_flat
            q_data[max_prove_size-table_size:] = alpha - torch.arange(0, table_size, dtype=torch.int32, device=quantized_diff_flat.device)
            if max_prove_size-table_size > end-start:
                q_data[end-start:max_prove_size-table_size] = alpha

            # if zk_prove.zk_logup_prove(p_data, q_data, max_prove_n, 0):
            #     print(f"prove segment {i} maxpoling logup success!")
            # else:
            #     print(f"prove segment {i} maxpoling logup failed!")
    # print(total_n)

    # 16777216 26    144.1   995
    # 8388608 25     75.0    497
    # 4194304 24     39.5    249
    # 2097152 23     21.9    230
    # 524288 21      9.0     74.6


    # 26 867.200
    # 25 433.600
    # 24 216.800
    # 23 140.000
    # 21 60
    # total=1717.6

    # 22 69.352
    # 21 60
    # 21 60
    # 20 29.95
    # 19 27.693
    # total=246.995

    # print("maxpool")

def process_linear_layer(input_tensor, module, quantized, bit_width):

    if len(input_tensor.shape) > 2:
        input_tensor = input_tensor.view(input_tensor.size(0), -1)
    
    # print(input_tensor.shape, )
    
    quantized_input = quantize(input_tensor, quantized, bit_width)
    quantized_weight = quantize(module.weight.data, quantized, bit_width)
    quantized_weight = quantized_weight.t()

    # 计算目标大小（最近的2^n）

    new_dim1 = next_power_of_two(quantized_input.size(0))  
    new_dim2 = next_power_of_two(quantized_input.size(1))  

    quantized_input_pad = torch.zeros(new_dim1, new_dim2, dtype=quantized_input.dtype, device=quantized_input.device)
    quantized_input_pad[:quantized_input.size(0), :quantized_input.size(1)] = quantized_input

    new_dim1 = next_power_of_two(quantized_weight.size(0))  
    new_dim2 = next_power_of_two(quantized_weight.size(1))  

    quantized_weight_pad = torch.zeros(new_dim1, new_dim2, dtype=quantized_weight.dtype, device=quantized_weight.device)
    quantized_weight_pad[:quantized_weight.size(0), :quantized_weight.size(1)] = quantized_weight

    res = torch.matmul(quantized_input_pad.to(torch.float64), quantized_weight_pad.to(torch.float64))
    
    output_tensor = dequantize(res, quantized)
    output_tensor = output_tensor.to(torch.float32)

    m, k = quantized_input_pad.size()
    _, n = quantized_weight_pad.size()

    logm = int(math.log2(m))
    logk = int(math.log2(k))
    logn = int(math.log2(n))

    # print(logm, logk, logn)
    # 两个shape一样
    # 0 15 12  16.564
    # 0 12 12  4.772
    # 0 12 4   3.801
    # total = 25.137

    # pdb.set_trace()
    # if zk_prove.zk_linear_prove(quantized_input_pad.to(torch.int), quantized_weight_pad.to(torch.int), res.to(torch.int), logm, logk, logn, 0) == 1:
    #     print("Linear Prove Success!")
    # else:
    #     print("Linear Prove Failed!")
    # print(quantized_input_pad.shape, quantized_weight_pad.shape)

    
    # print("linear")

# def process_avgpool_layer(input_tensor, module, quantized, bit_width):
#     quantized_input = quantize(input_tensor, quantized, bit_width)
#     quantized_output = module(quantized_input)

#     quantized_diff = quantized_output.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3) - quantized_input

#     # padding  
#     quantized_diff_pad = pad_to_next_power_of_two(quantized_diff)
#     pdb.set_trace()

#     # 一维sumcheck证明  
#     lognn = 2
#     one_line = quantized_diff_pad.size(-1)
#     stride = 2
#     batchsize = int(quantized_diff_pad.numel() / stride / stride)

#     # quantized_diff[:,:,:,:] = 0
#     # if zk_prove.zk_maxpooling_gkr_prove(quantized_diff.to(torch.int), lognn, batchsize, one_line, stride, 0) == 1:
#     #     print("maxpooling gkr prove success!\n")
#     # else:
#     #     print("maxpooling gkr prove failed!\n")

#     print("avgpool")

# def trace_model_layers(model, input_tensor, quantized, bit_width):
#     hooks = []
#     layer_info = []
    
#     def hook_fn(module, input, output, name):
#         layer_info.append({
#             'name': name,
#             'module': module,
#             'input': input[0] if input else None,
#             'output': output
#         })
#     pdb.set_trace()
#     for name, module in model.named_modules():
#         if name: 
#             hook = module.register_forward_hook(
#                 lambda m, i, o, n=name: hook_fn(m, i, o, n)
#             )
#             hooks.append(hook)
    
#     with torch.no_grad():
#         model(input_tensor)
    
#     for hook in hooks:
#         hook.remove()

#     for info in layer_info:
#         module = info['module']
#         input_tensor = info['input']
#         output_tensor = info['output']
#         layer_name = info['name']
        
#         if isinstance(module, nn.Conv2d):
#             process_conv_layer(input_tensor, output_tensor, module)
#         elif isinstance(module, nn.ReLU):
#             process_relu_layer(input_tensor, output_tensor, module)
#         elif isinstance(module, nn.MaxPool2d):
#             process_maxpool_layer(input_tensor, output_tensor, module)
#         elif isinstance(module, nn.Linear):
#             process_linear_layer(input_tensor, output_tensor, module)
#         else:
#             print(f"未处理的层类型: {type(module).__name__} - {layer_name}")

def trace_model_layers(model, input_tensor, quantized, bit_width):
    
    # 当前处理的张量
    current_tensor = input_tensor
    flag = 0
    # 手动遍历每一层
    def process_module(module, name, parent_name=""):
        nonlocal current_tensor
        nonlocal flag
        
        full_name = f"{parent_name}.{name}" if parent_name else name
        
        if len(list(module.children())) == 0:
            # 保存输入
            input_snapshot = current_tensor.clone() if current_tensor is not None else None

            # 处理特定类型的层
            if isinstance(module, nn.Conv2d):
                process_conv_layer(input_snapshot, module, quantized, bit_width, flag)
                flag = 1
                with torch.no_grad():
                    output_tensor = module(current_tensor)
            elif isinstance(module, nn.ReLU):
                process_relu_layer(input_snapshot, module, quantized, bit_width)
                with torch.no_grad():
                    output_tensor = module(current_tensor)
            elif isinstance(module, nn.MaxPool2d):
                process_maxpool_layer(input_snapshot, module, quantized, bit_width)
                with torch.no_grad():
                    output_tensor = module(current_tensor)
                    # print(current_tensor.shape, output_tensor.shape)
            elif isinstance(module, nn.Linear):
                # print(current_tensor.shape, input_snapshot.shape)
                process_linear_layer(input_snapshot, module, quantized, bit_width)
                with torch.no_grad():
                    if len(current_tensor.shape) > 2:
                        current_tensor = current_tensor.view(current_tensor.size(0), -1)
                    output_tensor = module(current_tensor)
            # elif isinstance(module, nn.AdaptiveAvgPool2d):
            #     # pdb.set_trace()
            #     process_avgpool_layer(input_snapshot, module, quantized, bit_width)
            #     with torch.no_grad():
            #         if len(current_tensor.shape) > 2:
            #             current_tensor = current_tensor.view(current_tensor.size(0), -1)
            #         output_tensor = module(current_tensor)
            else:
                # pdb.set_trace()
                print(f"未处理的层类型: {type(module).__name__} - {full_name}")
                with torch.no_grad():
                    output_tensor = module(current_tensor)
                    # print(current_tensor.shape, output_tensor.shape)
            
            # 更新当前张量
            current_tensor = output_tensor
        else:
            # 对于容器模块（如Sequential），递归处理其子模块
            for child_name, child_module in module.named_children():
                process_module(child_module, child_name, full_name)

    # 从根模块开始处理
    process_module(model, model.__class__.__name__)
    

def application(model_type, ckpt_load_path, classnum, quantized, bit_width):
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

    weight = torch.load(ckpt_load_path) 
    model.load_state_dict(weight['model_state_dict'])
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    test_input = torch.randn(1, 3, 896, 896).to(device)    # 1.9123s
    # test_input = torch.randn(1, 3, 224, 224).to(device)  # 0.5317s

    # trace_model_layers(model, test_input, quantized, bit_width)
    # 开始计时
    start_time = time.time()
    
    trace_model_layers(model, test_input, quantized, bit_width)
    
    # 结束计时
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"trace_model_layers 执行时长: {elapsed_time:.4f} 秒")


if __name__ == "__main__":
    model_type = "vgg16"
    ckpt_load_path = f"/data2/cyx/verfcnn/ckpt/{model_type}/epoch030.pth"
    classnum = 10
    quantized = 12
    bit_width = 19
    application(model_type, ckpt_load_path, classnum, quantized, bit_width)


