import torch
import numpy as np
from torch import nn
import os

def cacl_std(arr):
    return np.array(arr).std()

def cacl_acc(file):
    session = 3
    subject = 15
    all_mean = 0
    f = open(os.path.join(file,'ACC.txt'), 'w')
    for i in range(session):
        arr = []
        total = 0
        for j in range(subject):
            ck = torch.load(os.path.join(file, f'checkpoint_{i+1}_{j+1}.pkl'), map_location='cuda:0')
            f.write('{}_{}\t{:.4f}\n'.format(i+1, j+1, ck['ACC']))
            arr.append(ck['ACC'])
            total += ck['ACC']
        mean = total / subject
        all_mean += mean
        std = cacl_std(arr)
        f.write('mean: session{}\t{:.4f}\n'.format(i + 1, mean))
        f.write('std : session{}\t{:.4f}\n'.format(i + 1, std))
    f.write('\n all_mean: {}\n'.format(all_mean/session))

def cacl_acc_deap(file):
    subject = 32
    f = open(os.path.join(file,'ACC.txt'), 'w')

    arr = []
    total = 0
    for j in range(subject):
        ck = torch.load(os.path.join(file, f'checkpoint_{j+1}.pkl'), map_location='cuda:0')
        f.write('{}\t{:.4f}\n'.format(j+1, ck['ACC']))
        arr.append(ck['ACC'])
        total += ck['ACC']
    mean = total / subject
    std = cacl_std(arr)
    f.write('mean:{:.4f}\n'.format(mean))
    f.write('std :{:.4f}\n'.format(std))


if __name__ == '__main__':
    cacl_acc('SEED_IV_independent_checkpoint_2025_07_09_09_05_50')
