import torch
import torch.nn as nn
import numpy as np
import random
from config_files import seed_Configs
from dataset.dataloader1 import data_generator
from utils import *
from model import model_seed


import os
from itertools import cycle
import time
import pdb
# from torch_geometric.data import Data, DataLoader
from datetime import datetime


# path_de = "F:\EEG\TFS_model\SEED_data_dependent_de_LDS_k折"

path_movingave = r"D:\研究生\EEG code\processed_data\SEED_data_dependent_moveaver"

config = seed_Configs.Config()
batch_size = config.batch_size
epochs = config.num_epoch
lr = config.lr
weight_decay = config.weight_decay
device = config.device

DATASETS = ['SEED', 'SEED_IV', 'MPED']
# DATASET = path.strip().split('/')[-2]
DATASET = 'SEED'
# assert DATASET in DATASETS
# DEPENDENT = path.strip().split('/')[-1]
DEPENDENT = 'data_dependent'
if DEPENDENT == 'data_independent':
    DATASET = DATASET + '_' + DEPENDENT


def writeEachEpoch(people, j, epoch, batchsize, lr, temperature, acc):

    log = []
    log.append(f'{DATASET}\t{people}\t{j}\t{temperature}\t'
               f'{batchsize}\t{epoch}\t{lr}\t{config.dropout}\t{acc:.4f}\n')
    with open(
            f'./{DATASET}_jointly_checkpoint_{time}/{DATASET}_All_log.txt',
            'a') as f:
        f.writelines(log)


def updatelog(people, j, epoch, acc):
    log = []
    log.append(f'{DATASET}\t{people}\t{j}\t{epoch}\t{lr}\t{batch_size}\t{acc:.4f}\n')
    with open(f'./{DATASET}_jointly_checkpoint_{time}/{DATASET}_UPDATE_LOG.txt', 'a') as f:
        f.writelines(log)


def test(net, test_data, test_label, people, j, highest_acc, epoch):

    test_loader = data_generator(test_data, test_label, config, True)
    # net.testmode = True
    net.eval()
    epoch_loss = 0.0
    correct_pred = 0

    with torch.no_grad():
        for ind, (x, y) in enumerate(test_loader):
            x = x.to(torch.float32)
            batch = x.shape[0]
            x, y = x.to(device), y.to(device)
            out = net(x)
            _, pre = torch.max(out, dim=1)

            correct_pred += sum([1 for a, b in zip(pre, y) if a == b])

    # ACC = correct_pred / ((ind + 1) * batch_size)
    ACC = correct_pred / (ind * batch_size + batch)  # drop_last 设为Flase时
    if ACC >= highest_acc:
        updatelog(people, j, epoch, ACC)
        highest_acc = ACC
        ck = {}
        ck['epoch'] = epoch
        ck['model'] = net.state_dict()
        ck['ACC'] = ACC

        torch.save(ck, f'{DATASET}_jointly_checkpoint_{time}/checkpoint_{people}_{j}.pkl')

    net.train()
    # net.testmode=False
    return highest_acc, ACC


def train(train_data, train_label, test_data, test_label, people, j):

    con = NTXentLoss(device, config.batch_size, config.Context_Cont.temperature,
                     config.Context_Cont.use_cosine_similarity)

    highest_acc = 0.0

    if not os.path.exists(f'{DATASET}_jointly_checkpoint_{time}'):
        os.makedirs(f'{DATASET}_jointly_checkpoint_{time}')

    if os.path.exists(f'{DATASET}_jointly_checkpoint_{time}/checkpoint_{people}_{j}.pkl'):
        check = torch.load(f'{DATASET}_jointly_checkpoint_{time}/checkpoint_{people}_{j}.pkl')
        highest_acc = check['ACC']

    net = model_seed.FS_Model(config, testmode=False)
    net = net.to(device)
    net.testmode = True
    net.train()
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)

    loader = data_generator(train_data, train_label, config, True)
    for epoch in range(epochs):

        epoch_loss = 0.0
        epoch_loss1 = 0.0
        epoch_loss2 = 0.0

        correct_pred = 0

        for ind, (x, y) in enumerate(loader):
            x = x.to(torch.float32)
            batch = x.shape[0]
            x, y = x.to(device), y.to(device)

            out = net(x)

            _, pred = torch.max(out, dim=1)

            correct_pred += sum([1 for a, b in zip(pred, y) if a == b])

            loss_ = criterion(out, y.long())

            loss = loss_
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            # epoch_loss1 += float(loss1.item())
            # epoch_loss2 += float(loss3.item())

        highest_acc, current_acc = test(net, test_data, test_label, people, j, highest_acc, epoch)

        writeEachEpoch(people, j, epoch, batch_size, lr, 0.25, current_acc)

        # denominator = (ind + 1) * batch_size
        denominator = (ind * batch_size + batch)  # drop_last 设为Flase时
        if epoch % 5 == 0:
            print()
            print(f'-----highest_acc {highest_acc:.4f} current_acc {current_acc:.4f}-----')
            print('Dataset: ', DATASET)
            print(f'batch {batch_size}, lr {lr}')
            print()
        # if highest_acc == 1:
        #     break
        print(f'Epoch [{epoch}/{epochs}] \n'
              f'Loss total_Loss[{epoch_loss / (ind + 1):.4f}]  point_loss[{epoch_loss1 / (ind + 1):.4f}]'
              f'ACC[{correct_pred / denominator:.4f}]\n')


def get_k_fold_data(k, i, X, y):
    # 返回第i折交叉验证时所需要的训练和测试数据，分开放，X_train为训练数据，X_test为验证数据
    assert k > 1
    fold_size = X.shape[0] // k  # 每份的个数:数据总条数/折数（向下取整）

    X_train, y_train = None, None
    X_test, y_test = None, None
    for j in range(k):
        idx = slice(j * fold_size, (j + 1) * fold_size)  # slice(start,end,step)切片函数 得到测试集的索引

        X_part, y_part = X[idx, :], y[idx]  # 只对第一维切片即可
        if j == i:  # 第i折作test
            X_test, y_test = X_part, y_part
        elif X_train is None:
            X_train, y_train = X_part, y_part
        else:
            X_train = np.concatenate((X_train, X_part), 0)  # 其他剩余折进行拼接 也仅第一维
            y_train = np.concatenate((y_train, y_part), 0)
    return X_train, y_train, X_test, y_test


def runs(people):
    print(f'load object {people}\'s data.....')
    # train_data = np.load(path + '/' + 'train_dataset_{}.npy'.format(people))
    X_train = np.load(path_movingave + '/' + 'train_dataset_{}.npy'.format(people))
    y_train = np.load(path_movingave + '/' + 'train_labelset_{}.npy'.format(people))
    # test_data = np.load(path + '/' + 'test_dataset_{}.npy'.format(people))
    # test_data = np.load(path_de + '/' + 'test_dataset_{}.npy'.format(people))
    # test_label = np.load(path_de + '/' + 'test_labelset_{}.npy'.format(people))
    print('loaded!')

    index = [i for i in range(len(X_train))]  # 打乱数据
    random.shuffle(index)
    X_train = X_train[index]
    y_train = y_train[index]

    for j in range(5):
        print(f'第{j+1}折\n')
        data = get_k_fold_data(5, j, X_train, y_train)
        train(*data, people, j+1)


if __name__ == '__main__':

    start_time = datetime.now()
    time = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
    for i in range(0, 1):
        runs(i + 1)
    print(f"Training time is : {datetime.now() - start_time}")

