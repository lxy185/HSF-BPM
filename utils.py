import math
import os
import torch
import numpy as np
from torch import nn
# from torch_geometric.data import Data, DataLoader, Dataset, Batch
from config_files import seed_Configs
import itertools
from scipy.spatial.distance import cdist
from collections import OrderedDict
import torch.nn.functional as F
from model.dynamic_conv import Dynamic_conv2d


def left(data):
    l = [0, 3, 5, 6, 7, 8, 14, 15, 16, 17, 23, 24, 25, 26, 32, 33, 34, 35, 41, 42, 43, 44, 50, 51, 52, 57, 58]  # 27
    left_data = data[:, l, :]
    return left_data


def right(data):
    l = [2, 4, 10, 11, 12, 13, 19, 20, 21, 22, 28, 29, 30, 31, 37, 38, 39, 40, 46, 47, 48, 49, 54, 55, 56, 60, 61]  # 27
    right_data = data[:, l, :]
    return right_data


def front(data):
    front_data = data[:, :23, :]  # 23
    return front_data


def behind(data):
    behind_data = data[:, 32:, :]  # 30
    return behind_data


def s_pos_deap(data):
    s_d = torch.zeros((data.shape[0], 9, 9, data.shape[2]), device='cuda')
    s_d[:, 0, 3, :] = data[:, 0, :]
    s_d[:, 1, 3, :] = data[:, 1, :]
    s_d[:, 2, 2, :] = data[:, 2, :]
    s_d[:, 2, 0, :] = data[:, 3, :]
    s_d[:, 3, 1, :] = data[:, 4, :]
    s_d[:, 3, 3, :] = data[:, 5, :]
    s_d[:, 4, 2, :] = data[:, 6, :]
    s_d[:, 4, 0, :] = data[:, 7, :]
    s_d[:, 5, 1, :] = data[:, 8, :]
    s_d[:, 5, 3, :] = data[:, 9, :]
    s_d[:, 6, 2, :] = data[:, 10, :]
    s_d[:, 6, 0, :] = data[:, 11, :]
    s_d[:, 7, 3, :] = data[:, 12, :]
    s_d[:, 8, 3, :] = data[:, 13, :]
    s_d[:, 8, 4, :] = data[:, 14, :]
    s_d[:, 6, 4, :] = data[:, 15, :]
    s_d[:, 0, 5, :] = data[:, 16, :]
    s_d[:, 1, 5, :] = data[:, 17, :]
    s_d[:, 2, 4, :] = data[:, 18, :]
    s_d[:, 2, 6, :] = data[:, 19, :]
    s_d[:, 2, 8, :] = data[:, 20, :]
    s_d[:, 3, 7, :] = data[:, 21, :]
    s_d[:, 3, 5, :] = data[:, 22, :]
    s_d[:, 4, 4, :] = data[:, 23, :]
    s_d[:, 4, 6, :] = data[:, 24, :]
    s_d[:, 4, 8, :] = data[:, 25, :]
    s_d[:, 5, 7, :] = data[:, 26, :]
    s_d[:, 5, 5, :] = data[:, 27, :]
    s_d[:, 6, 6, :] = data[:, 28, :]
    s_d[:, 6, 8, :] = data[:, 29, :]
    s_d[:, 7, 5, :] = data[:, 30, :]
    s_d[:, 8, 5, :] = data[:, 31, :]
    s_d = s_d.permute(0, 3, 1, 2)
    return s_d


def s_pos_deap_inverse(data):
    data = data.permute(0, 2, 3, 1)
    d = torch.zeros((data.shape[0], 32, data.shape[3]), device='cuda')
    d[:, 0, :] = data[:, 0, 3, :]
    d[:, 1, :] = data[:, 1, 3, :]
    d[:, 2, :] = data[:, 2, 2, :]
    d[:, 3, :] = data[:, 2, 0, :]
    d[:, 4, :] = data[:, 3, 1, :]
    d[:, 5, :] = data[:, 3, 3, :]
    d[:, 6, :] = data[:, 4, 2, :]
    d[:, 7, :] = data[:, 4, 0, :]
    d[:, 8, :] = data[:, 5, 1, :]
    d[:, 9, :] = data[:, 5, 3, :]
    d[:, 10, :] = data[:, 6, 2, :]
    d[:, 11, :] = data[:, 6, 0, :]
    d[:, 12, :] = data[:, 7, 3, :]
    d[:, 13, :] = data[:, 8, 3, :]
    d[:, 14, :] = data[:, 8, 4, :]
    d[:, 15, :] = data[:, 6, 4, :]
    d[:, 16, :] = data[:, 0, 5, :]
    d[:, 17, :] = data[:, 1, 5, :]
    d[:, 18, :] = data[:, 2, 4, :]
    d[:, 19, :] = data[:, 2, 6, :]
    d[:, 20, :] = data[:, 2, 8, :]
    d[:, 21, :] = data[:, 3, 7, :]
    d[:, 22, :] = data[:, 3, 5, :]
    d[:, 23, :] = data[:, 4, 4, :]
    d[:, 24, :] = data[:, 4, 6, :]
    d[:, 25, :] = data[:, 4, 8, :]
    d[:, 26, :] = data[:, 5, 7, :]
    d[:, 27, :] = data[:, 5, 5, :]
    d[:, 28, :] = data[:, 6, 6, :]
    d[:, 29, :] = data[:, 6, 8, :]
    d[:, 30, :] = data[:, 7, 5, :]
    d[:, 31, :] = data[:, 8, 5, :]

    return d


def s_pos(data):
    s_d = torch.zeros((data.shape[0], 9, 9, data.shape[2]), device='cuda')
    s_d[:, 0, 3:6, :] = data[:, 0:3, :]
    s_d[:, 1, [3, 5], :] = data[:, 3:5, :]
    s_d[:, 2, :, :] = data[:, 5:14, :]
    s_d[:, 3, :, :] = data[:, 14:23, :]
    s_d[:, 4, :, :] = data[:, 23:32, :]
    s_d[:, 5, :, :] = data[:, 32:41, :]
    s_d[:, 6, :, :] = data[:, 41:50, :]
    s_d[:, 7, 1:8, :] = data[:, 50:57, :]
    s_d[:, 8, 2:7, :] = data[:, 57:62, :]
    s_d = s_d.permute(0, 3, 1, 2)
    return s_d


def s_pos_inverse(data):
    data = data.permute(0, 2, 3, 1)
    d = torch.zeros((data.shape[0], 62, data.shape[3]), device='cuda')
    d[:, 0:3, :] = data[:, 0, 3:6, :]
    d[:, 3:5, :] = data[:, 1, [3, 5], :]
    d[:, 5:14, :] = data[:, 2, :, :]
    d[:, 14:23, :] = data[:, 3, :, :]
    d[:, 23:32, :] = data[:, 4, :, :]
    d[:, 32:41, :] = data[:, 5, :, :]
    d[:, 41:50, :] = data[:, 6, :, :]
    d[:, 50:57, :] = data[:, 7, 1:8, :]
    d[:, 57:62, :] = data[:, 8, 2:7, :]

    return d


def s_weight(data):
    # s = nn.Parameter(torch.ones(62))
    s_d = torch.zeros((9, 9), device='cuda')
    s_d[0, 3:6] = data[0:3]
    s_d[1, 3] = data[3]
    s_d[1, 5] = data[4]
    s_d[2, :] = data[5:14]
    s_d[3, :] = data[14:23]
    s_d[4, :] = data[23:32]
    s_d[5, :] = data[32:41]
    s_d[6, :] = data[41:50]
    s_d[7, 1:8] = data[50:57]
    s_d[8, 2:7] = data[57:62]
    return s_d


def return_62(data):
    # a = torch.zeros(62)
    a = np.zeros(62)
    a[:3] = data[0, 3:6]
    a[3] = data[1, 3]
    a[4] = data[1, 5]
    a[5:14] = data[2, :9]
    a[14:23] = data[3, :9]
    a[23:32] = data[4, :9]
    a[32:41] = data[5, :9]
    a[41:50] = data[6, :9]
    a[50:57] = data[7, 1:8]
    a[57:62] = data[8, 2:7]
    # a_np = a.numpy()
    return a


def sup(data, data1):
    data = data.permute(0, 2, 3, 1)
    data[:, 0, 0:3, :] = data1[:, 0:3, :]
    data[:, 0, 6:9, :] = data1[:, 3:6, :]
    data[:, 1, 0:3, :] = data1[:, 6:9, :]
    data[:, 1, 4, :] = data1[:, 9, :]
    data[:, 1, 6:9, :] = data1[:, 10:13, :]
    data[:, 7, 0, :] = data1[:, 13, :]
    data[:, 7, 8, :] = data1[:, 14, :]
    data[:, 8, 0:2, :] = data1[:, 15:17, :]
    data[:, 8, 7:9, :] = data1[:, 17:19, :]
    data = data.permute(0, 3, 1, 2)
    return data


def saptial_pos(data):
    saptial_data = torch.zeros((9, 9))
    saptial_data[0, 3] = data[0]
    saptial_data[0, 4] = data[1]
    saptial_data[0, 5] = data[2]
    saptial_data[1, 3] = data[3]
    saptial_data[1, 5] = data[4]
    k = 0
    m = 0
    for i in range(5, 62):

        saptial_data[2 + k, 0 + m] = data[i]
        m += 1
        if m == 9:
            m = 0
            k += 1
            if k == 5:
                m += 1
        if k >= 5:
            if m == 8:
                m = 2
                k += 1
    return saptial_data


class SKAttention2D_dy(nn.Module):

    def __init__(self, in_channel=10, out_channel=20, kernels=[3, 5], n=4, reduction=16, group=1, L=32, stride=1):
        super().__init__()
        self.out_channel = out_channel
        self.d = max(L, out_channel // reduction)
        self.convs = nn.ModuleList([])
        for m, k in enumerate(kernels):
            # j = para_list[m]
            self.convs.append(
                nn.Sequential(OrderedDict([
                    ('conv', Dynamic_conv2d(in_channel, out_channel, K=n, kernel_size=k, stride=stride, padding=k // 2,
                                            groups=group)),
                    ('bn', nn.BatchNorm2d(out_channel)),
                    # ('relu', nn.ReLU()),
                    ('dropout', nn.Dropout(0.3)),
                ]))
            )
        self.fc = nn.Linear(out_channel, self.d)
        self.fcs = nn.ModuleList([])
        for i in range(len(kernels)):
            self.fcs.append(nn.Linear(self.d, out_channel))
        self.softmax = nn.Softmax(dim=0)
        self.to_latent = nn.Identity()

    def forward(self, x):
        bs, c, _, _ = x.size()

        conv_outs = []
        ### split
        for i, conv in enumerate(self.convs):
            if i == 0:
                out = conv(x)
                # out = self.para1 * conv(x)
            elif i == 1:
                out = conv(x)
                # out = self.para2 * conv(x)
            conv_outs.append(out)

        feats = torch.stack(conv_outs, 0)  # k,bs,channel,9,9

        ### fuse
        U = sum(conv_outs)  # bs,c,9,9

        ### reduction channel
        S = nn.functional.adaptive_avg_pool2d(U, (1, 1)).squeeze()  # bs,c
        Z = self.fc(S)  # bs,d

        ### calculate attention weight
        weights = []
        for fc in self.fcs:
            weight = fc(Z)
            weights.append(weight.view(bs, self.out_channel, 1, 1))  # bs,channel
        attention_weughts = torch.stack(weights, 0)  # k,bs,channel,1,1
        attention_weughts = self.softmax(attention_weughts)  # k,bs,channel,1,1

        ### fuse
        V = (attention_weughts * feats).sum(0)  # bs,channel,9,9
        V = self.to_latent(V)
        return V


def cacl_std(arr):
    return np.array(arr).std()



def cacl_acc_k_fold():
    denominator = 45
    total = 0.0
    tmp = []
    arr = []
    f = open('SEED_jointly_checkpoint/ACC.txt', 'w')
    for i in range(denominator):
        k_fold_mean = 0
        for j in range(5):
            ck = torch.load(f'SEED_jointly_checkpoint/checkpoint_{i + 1}_{j + 1}.pkl',
                            map_location='cuda:0')
            print(ck['ACC'])
            k_fold_mean += ck['ACC']
            if j == 4:
                k_fold_mean = k_fold_mean / 5
        f.write('{}\t{:.4f}\n'.format(i + 1, k_fold_mean))

        total += k_fold_mean
        tmp.append(k_fold_mean)

        if len(tmp) == 3:
            tmp.sort(reverse=False)
            arr.append(tmp[0])
            arr.append(tmp[1])
            arr.append(tmp[2])
            tmp = []
    print('total: {:.4f}'.format(total / denominator))

    print(cacl_std(arr))




if __name__ == '__main__':
    cacl_acc_k_fold()

