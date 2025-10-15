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
from torch.optim import lr_scheduler

# path_de = "F:\EEG\TFS_model\SEED_data_dependent_de_LDS_k折"
path_movingave = r"D:\EEG code\processed_data\SEED_data_independent_LDS"


config = seed_Configs.Config()
batch_size = config.batch_size
epochs = config.num_epoch
lr = config.lr
weight_decay = config.weight_decay
weight_decay1 = 1e-4
device = config.device

DATASETS = ['SEED', 'SEED_IV', 'MPED']
# DATASET = path.strip().split('/')[-2]
DATASET = 'SEED'
# assert DATASET in DATASETS
# DEPENDENT = path.strip().split('/')[-1]
# DEPENDENT = 'data_dependent'
# if DEPENDENT == 'data_independent':
#     DATASET = DATASET + '_' + DEPENDENT


def writeEachEpoch(people, session, epoch, batchsize, lr, temperature, acc):

    log = []
    log.append(f'{DATASET}\t{people}\t{session}\t{temperature}\t'
               f'{batchsize}\t{epoch}\t{lr}\t{config.dropout}\t{acc:.4f}\n')
    with open(
            f'./{DATASET}_independent_checkpoint_{time}/{DATASET}_All_log.txt',
            'a') as f:
        f.writelines(log)


def updatelog(people, session, epoch, acc):
    log = []
    log.append(f'{DATASET}\t{people}\t{session}\t{epoch}\t{lr}\t{batch_size}\t{acc:.4f}\n')
    with open(f'./{DATASET}_independent_checkpoint_{time}/{DATASET}_UPDATE_LOG.txt', 'a') as f:
        f.writelines(log)


def test(net, test_data, test_label, people, session, highest_acc, epoch):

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

        torch.save(ck, f'{DATASET}_independent_checkpoint_{time}/checkpoint_{session}_{people}.pkl')

    net.train()
    # net.testmode=False
    return highest_acc, ACC


def train(train_data, train_label, test_data, test_label, people, session):

    highest_acc = 0.0

    if not os.path.exists(f'{DATASET}_independent_checkpoint_{time}'):
        os.makedirs(f'{DATASET}_independent_checkpoint_{time}')

    if os.path.exists(f'{DATASET}_independent_checkpoint_{time}/checkpoint_{session}_{people}.pkl'):
        check = torch.load(f'{DATASET}_independent_checkpoint_{time}/checkpoint_{session}_{people}.pkl')
        highest_acc = check['ACC']

    net = model_seed.FS_Model(config, testmode=False)
    net = net.to(device)
    net.testmode = True
    net.train()
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay1)
    # scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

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

        # scheduler.step()
        highest_acc, current_acc = test(net, test_data, test_label, people, session, highest_acc, epoch)

        writeEachEpoch(people, session, epoch, batch_size, lr, 0.25, current_acc)

        # denominator = (ind + 1) * batch_size
        denominator = (ind * batch_size + batch)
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

def runs(session, people):
    print(f'session{session}: load people {people}\'s data.....')

    train_data = np.load(path_movingave + f'/session{session}/{people}/train_data.npy')
    train_label = np.load(path_movingave + f'/session{session}/{people}/train_label.npy')
    test_data = np.load(path_movingave + f'/session{session}/{people}/test_data.npy')
    test_label = np.load(path_movingave + f'/session{session}/{people}/test_label.npy')
    print('loaded!')

    train(train_data, train_label, test_data, test_label, people, session)


if __name__ == '__main__':

    start_time = datetime.now()
    time = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
    for i in range(1, 4):
        for j in range(1, 16):
            runs(i, j)
    print(f"Training time is : {datetime.now() - start_time}")

