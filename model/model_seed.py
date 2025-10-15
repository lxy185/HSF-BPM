import math
import torch.nn.init

from utils import *
from vision_mamba.model import Vim, Vit, Vit1, Vim_2patch, Vit_2patch, mamba
from timm.models.vision_transformer import VisionTransformer


class FS_Model(nn.Module):
    def __init__(self, configs, testmode=False):
        super(FS_Model, self).__init__()
        self.inchannel = 5
        self.outchannel = 20
        self.config = configs
        self.testmode = testmode

        self.mlp1 = nn.Sequential(
            *[nn.Sequential(nn.Linear(self.inchannel, self.outchannel),
                            # nn.ReLU(),
                            # nn.Linear(self.inchannel, self.outchannel),
                            nn.BatchNorm1d(self.outchannel),
                            nn.Dropout(configs.dropout),
                            ) for _ in
              range(62)],
        )

        self.SKAttention2D_dy = SKAttention2D_dy(in_channel=self.outchannel, out_channel=self.outchannel*2,
                                                 kernels=[3, 5], n=3, reduction=2, stride=1)

        self.Vim_2patch = Vim_2patch(dim=320, dt_rank='auto', dim_inner=320, d_state=8, num_classes=3, patch_s=1,
                                     channels=self.outchannel*2, depth=3, dropout=configs.dropout)


    def forward(self, x1):

        if not self.testmode:
            pass
        else:
            B, C, N = x1.shape
            mlp_outs = []
            for i in range(62):
                mlp_outs.append(self.mlp1[i](x1[:, i, :]))
            y1 = torch.stack(mlp_outs, 1)
            # y1 = self.cnn(x1)
            s = s_pos(y1)
            s = self.SKAttention2D_dy(s)

            out = self.Vim_2patch(s)
            return out

