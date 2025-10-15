import torch
import torch.nn as nn
import numpy as np
import random
from config_files import seed_Configs
from dataset.dataloader1 import data_generator
from utils import *
from model import model_deap
import os
from itertools import cycle
import time
import pdb
# from torch_geometric.data import Data, DataLoader
from datetime import datetime
from sklearn.preprocessing import StandardScaler

# path_de = "F:\EEG\TFS_model\SEED_data_dependent_de_LDS_k折"

path = r"D:\EEG code\processed_data\DEAP_DE_1"

config = seed_Configs.Config()
batch_size = config.batch_size
epochs = config.num_epoch
lr = config.lr
weight_decay = config.weight_decay
weight_decay1 = 1e-4
device = config.device

DATASETS = ['SEED', 'SEED_IV', 'DEAP_arousal', 'DEAP_valence']
# DATASET = path.strip().split('/')[-2]
DATASET = 'DEAP_valence'
# assert DATASET in DATASETS
# DEPENDENT = path.strip().split('/')[-1]
DEPENDENT = 'data_independent'
if DEPENDENT == 'data_independent':
    DATASET = DATASET + '_' + DEPENDENT


def writeEachEpoch(people, epoch, batchsize, lr, temperature, acc):

    log = []
    log.append(f'{DATASET}\t{people}\t{temperature}\t'
               f'{batchsize}\t{epoch}\t{lr}\t{config.dropout}\t{acc:.4f}\n')
    with open(
            f'./{DATASET}_jointly_checkpoint_{time}/{DATASET}_All_log.txt',
            'a') as f:
        f.writelines(log)


def updatelog(people, epoch, acc):
    log = []
    log.append(f'{DATASET}\t{people}\t{epoch}\t{lr}\t{batch_size}\t{acc:.4f}\n')
    with open(f'./{DATASET}_jointly_checkpoint_{time}/{DATASET}_UPDATE_LOG.txt', 'a') as f:
        f.writelines(log)


def test(net, test_data, test_label, people, highest_acc, epoch):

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
    ACC = correct_pred / (ind * batch_size + batch)
    if ACC >= highest_acc:
        updatelog(people, epoch, ACC)
        highest_acc = ACC
        ck = {}
        ck['epoch'] = epoch
        ck['model'] = net.state_dict()
        ck['ACC'] = ACC

        torch.save(ck, f'{DATASET}_jointly_checkpoint_{time}/checkpoint_{people}.pkl')

    net.train()
    # net.testmode=False
    return highest_acc, ACC


def train(train_data, train_label, test_data, test_label, people):

    con = NTXentLoss(device, config.batch_size, config.Context_Cont.temperature,
                     config.Context_Cont.use_cosine_similarity)

    highest_acc = 0.0

    if not os.path.exists(f'{DATASET}_jointly_checkpoint_{time}'):
        os.makedirs(f'{DATASET}_jointly_checkpoint_{time}')

    if os.path.exists(f'{DATASET}_jointly_checkpoint_{time}/checkpoint_{people}.pkl'):
        check = torch.load(f'{DATASET}_jointly_checkpoint_{time}/checkpoint_{people}.pkl')
        highest_acc = check['ACC']

    net = model_deap.FS_Model(config, testmode=False)
    net = net.to(device)
    net.testmode = True
    net.train()
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay1)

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

        highest_acc, current_acc = test(net, test_data, test_label, people, highest_acc, epoch)

        writeEachEpoch(people, epoch, batch_size, lr, 0.25, current_acc)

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


def runs(ind, people):
    print(f'load object {people}\'s data.....')

    test_data = np.load(path + '/' + 'data' + '/' + 'data_{}.npy'.format(people))
    test_label = np.load(path + '/' + 'label' + '/' + ind + '/' + 'label_{}.npy'.format(people))
    train_data, train_label = None, None
    for sub in range(1,33):
        data_part = np.load(path + '/' + 'data' + '/' + 'data_{}.npy'.format(sub))
        label_part = np.load(path + '/' + 'label' + '/' + ind + '/' + 'label_{}.npy'.format(sub))
        if sub == people:
            continue
        elif train_data is None:
            train_data = data_part
            train_label = label_part
        else:
            train_data = np.concatenate((train_data, data_part), 0)
            train_label = np.concatenate((train_label, label_part), 0)

    print('loaded!')


    train(train_data, train_label, test_data, test_label, people)



if __name__ == '__main__':
    if DATASET.find('DEAP_arousal') != -1:
        indicator = 'arousal'
    elif DATASET.find('DEAP_valence') != -1:
        indicator = 'valence'
    start_time = datetime.now()
    time = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
    for i in range(0, 32):
        runs(indicator, i + 1)
    print(f"Training time is : {datetime.now() - start_time}")

