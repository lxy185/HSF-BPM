import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

import numpy as np


class Load_Dataset(Dataset):
    # Initialize your data, download, etc.
    def __init__(self, train_data, train_label, config):
        super(Load_Dataset, self).__init__()

        X_train = train_data

        y_train = train_label

        if isinstance(X_train, np.ndarray):
            self.x_data = torch.from_numpy(X_train)
            self.y_data = torch.from_numpy(y_train).long()
        else:
            self.x_data = X_train
            self.y_data = y_train

        self.len = X_train.shape[0]

    def __getitem__(self, index):

        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.len


def data_generator(data, label, configs, shuffle):

    dataset = Load_Dataset(data, label, configs)  # for self-supervised, the data are augmented here

    loader = torch.utils.data.DataLoader(dataset=dataset, batch_size=configs.batch_size,
                                         shuffle=shuffle, drop_last=configs.drop_last,
                                         num_workers=0)

    return loader


