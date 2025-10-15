import torch
from model.model_seed import FS_Model
import numpy as np
from utils import *
from thop import profile
# from archs.ViT_model import get_vit, ViT_Aes

config = seed_Configs.Config()
model = FS_Model(config,testmode=True).to('cuda:0')

input1 = torch.randn(1, 62, 5,device='cuda:0')
flops, params = profile(model, inputs=(input1,))
print('FLOPs = ' + str(flops / 1000 ** 2) + 'M')
print('Params = ' + str(params / 1000 ** 2) + 'M')

