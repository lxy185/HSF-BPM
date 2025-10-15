import torch


class Config(object):
    def __init__(self):
        # model configs
        self.input_channels = 62
        self.de_inchannel = 5
        self.de_outchannel = 20
        self.gat_head = 4
        self.kernel_size = 3
        self.stride = 1
        self.final_out_channels = 248

        self.num_classes = 4
        self.dropout = 0.3
        self.features_len = 25
        self.device = ('cuda:0' if torch.cuda.is_available() else 'cpu')
        # training configs
        self.num_epoch = 30

        # optimizer parameters
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = 1e-3

        # data parameters
        self.drop_last = False
        self.batch_size = 128
        self.temperature = 0.2
        self.weight_decay = 8e-5

        self.d_model = 62
        self.d_ff = 124
        self.num_kernels = 6





