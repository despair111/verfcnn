import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm


import pdb


def two_to_one(X, W, Y, belta):   
    # Y = W * X  卷积
    b = X.size(0)
    c = X.size(1)
    d = W.size(0)
    n = X.size(2)
    m = W.size(2)

    padding = m//2
    n += 2*padding

    X_pad = F.pad(X, (padding, padding, padding, padding), mode="constant", value=0)
    X_one_dim = X_pad.view(1, 4, -1)

    W_one_dim = torch.zeros(d, c, n*m, dtype=torch.int32)
    for i_d in range(d):
        for i_c in range(c):
            for t in range(m):
                for l in range(m):
                    idx = (m-1-t)*n + (n-1-l)
                    W_one_dim[i_d][i_c][idx] = W[i_d][i_c][t][l]
    
    flag = 1

    # 2 dim check
    # for i_b in range(b):
    #     for i_d in range(d):
    #         for j in tqdm(range(n-2*padding)):
    #             for k in range(n-2*padding):
    #                 tmp = 0
    #                 for t in range(m):
    #                     for l in range(m):
    #                         for i_c in range(c):
    #                             tmp += X_pad[i_b][i_c][j+t][k+l]*W[i_d][i_c][t][l]
    #                 if tmp != Y[i_b][i_d][j][k]:
    #                     flag = 0


    # 1 dim check
    # for i_b in range(b):
    #     for i_d in range(d):
    #         for j in tqdm(range(n-2*padding)):
    #             for k in range(n-2*padding):
    #                 tmp = 0
    #                 for i in range(m*n):
    #                     for i_c in range(c):
    #                         idx = n*m-1+n*j+k-i
    #                         if idx < X_one_dim.size(2):
    #                             tmp += X_one_dim[i_b][i_c][idx]*W_one_dim[i_d][i_c][i]
    #                 if tmp != Y[i_b][i_d][j][k]:
    #                     flag = 0
                        # print(111)

    # 一维卷积 check
    # Y_one_dim = F.conv1d(X_one_dim.to(torch.float32), W_one_dim.flip(2).to(torch.float32),padding=(m*n)-1).to(torch.int32)
    # for i_b in range(b):
    #     for i_d in range(d):
    #         for j in tqdm(range(n-2*padding)):
    #             for k in range(n-2*padding):
    #                 idx = (m*n)-1 + j*n + k
    #                 if Y[i_b][i_d][j][k] != Y_one_dim[i_b][i_d][idx]:
    #                     flag = 0

    # 特殊情况多项式转化验证
    Y_one_dim = F.conv1d(X_one_dim.to(torch.float32), W_one_dim.flip(2).to(torch.float32),padding=(m*n)-1).to(torch.int32)
    for i_b in range(b):
        for i_d in range(d):
            tmp = 0
            for i_c in range(c):
                tmp += X_one_dim[i_b][i_c].sum()*W_one_dim[i_d][i_c].sum()
            # print(tmp,Y_one_dim[i_b][i_d].sum())
            if tmp != Y_one_dim[i_b][i_d].sum():
                flag = 0
                
    if flag == 0:
        print("2-D to 1-D Failed")
    else:
        print("2-D to 1-D Success")

    pdb.set_trace()


if __name__ == "__main__":
    b = 1
    c = 4  # 输入通道
    d = 4  # 输出通道

    n = 64
    m = 3

    belta = 2

    X = torch.randint(0, 100, size=(b,c,n,n), dtype=torch.int32)
    W = torch.randint(0, 10, size=(d,c,m,m), dtype=torch.int32)

    X_float32 = X.to(torch.float32)
    W_float32 = W.to(torch.float32)

    Y_float32 = F.conv2d(
        input=X_float32, 
        weight=W_float32,
        bias=None,
        stride=1,
        padding=1,
    )

    Y = Y_float32.to(torch.int32)

    # test1 = torch.tensor([[[1,2,3,4,5,6]]],dtype=torch.float32)
    # test2 = torch.tensor([[[1,2]]],dtype=torch.float32)
    # pdb.set_trace()
    # print(F.conv1d(test1, test2))

    two_to_one(X, W, Y, belta)



