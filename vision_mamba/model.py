"""VisionMambaBlock module."""
import math
from typing import Union

import torch
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import nn, Tensor
# from ssm import SSM
import torch.nn.functional as F
from einops import rearrange, repeat, einsum
from timm.models.vision_transformer import Block


# Pair
def pair(t):
    return t if isinstance(t, tuple) else (t, t)


def output_head(dim: int, num_classes: int):
    """
    Creates a head for the output layer of a model.

    Args:
        dim (int): The input dimension of the head.
        num_classes (int): The number of output classes.

    Returns:
        nn.Sequential: The output head module.
    """
    return nn.Sequential(
        nn.BatchNorm1d(dim),
        # nn.Dropout(0.7),
        # nn.LayerNorm(dim),
        nn.Linear(dim, num_classes),
    )

class transformer(nn.Module):

    def __init__(
            self,
            dim: int,
            pro_dim: int,
            num_heads: int = None,
            length: int = None,
            num_classes: int=None,
            dropout: float = 0.1,
            depth: int = 12,
            mlp_ratio: float = 4.,
            qkv_bias: bool = True,
            qk_norm: bool = False,
            proj_drop_rate: float = 0.,
            attn_drop_rate: float = 0.,

    ):
        super().__init__()
        self.dim = dim
        self.pro_dim = pro_dim
        self.length = length
        self.depth = depth
        self.norm = nn.LayerNorm(pro_dim)

        self.pro = nn.Linear(dim, pro_dim)
        # Dropout
        self.dropout = nn.Dropout(dropout)
        # class token
        self.cls_token = nn.Parameter(torch.randn(1, 1, pro_dim))

        # pos_embed
        self.pos_embed = nn.Parameter(torch.zeros(1, length + 1, pro_dim))

        # Latent
        self.to_latent = nn.Identity()
        # encoder layers
        self.blocks = nn.Sequential(*[
            Block(
                dim=pro_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                proj_drop=dropout,
                attn_drop=dropout,
                drop_path=dropout,
            )
            for i in range(depth)])
        # Output head
        self.output_head = output_head(pro_dim, num_classes)

    def forward(self, x: Tensor):
        x = self.pro(x)
        # x = self.norm(x)
        # Shape
        b, n, _ = x.shape
        # Cls tokens
        cls_tokens = repeat(self.cls_token, "() n d -> b n d", b=b)
        # Concatenate
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        # Forward pass with the layers
        x = self.blocks(x)
        # return only cls token
        x = x[:, 0, :]
        # x = x.mean(1)
        # Latent
        x = self.to_latent(x)
        # Output head with the cls tokens
        # return self.output_head(x)
        return x

class mamba(nn.Module):

    def __init__(
            self,
            dim: int,
            pro_dim: int,
            length: int = None,
            num_classes: int=None,
            dropout: float = 0.1,
            depth: int = 12,
            d_state: int = 8,
    ):
        super().__init__()
        self.dim = dim
        self.pro_dim = pro_dim
        self.length = length
        self.depth = depth
        self.norm = nn.LayerNorm(pro_dim)

        self.pro = nn.Linear(dim, pro_dim)
        # Dropout
        self.dropout = nn.Dropout(dropout)

        # pos_embed
        self.pos_embed = nn.Parameter(torch.zeros(1, length, pro_dim))

        # Latent
        self.to_latent = nn.Identity()
        # encoder layers
        self.blocks = nn.Sequential(*[
            vMambaBlock(
                d_model=pro_dim,
                d_inner=pro_dim*2,
                d_state=d_state
            )
            for i in range(depth)])
        # Output head
        self.output_head = output_head(pro_dim, num_classes)

    def forward(self, x: Tensor):
        x = self.pro(x)
        # x = self.norm(x)
        # Shape
        b, n, _ = x.shape

        x = x + self.pos_embed
        # Forward pass with the layers
        x = self.blocks(x)
        x = x.mean(1)
        # Latent
        x = self.to_latent(x)
        # Output head with the cls tokens
        # return self.output_head(x)
        return x

class Vit(nn.Module):

    def __init__(
            self,
            dim: int,
            num_heads: int = None,
            image_size: int = 224,
            patch_size: int = 16,
            channels: int = 3,
            num_classes: int=None,
            dropout: float = 0.1,
            depth: int = 12,
            mlp_ratio: float = 4.,
            qkv_bias: bool = True,
            qk_norm: bool = False,
            proj_drop_rate: float = 0.,
            attn_drop_rate: float = 0.,

    ):
        super().__init__()
        self.dim = dim
        self.image_size = image_size
        self.patch_size = patch_size
        self.channels = channels
        self.dropout = dropout
        self.depth = depth
        self.norm = nn.LayerNorm(dim)
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)
        patch_dim = channels * patch_height * patch_width

        self.to_patch_embedding = nn.Sequential(
            Rearrange(
                "b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
                p1=patch_height,
                p2=patch_height,
            ),
            nn.Linear(patch_dim, dim),
        )
        # Dropout
        self.dropout = nn.Dropout(dropout)
        # class token
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))

        # pos_embed
        length = 1 + (self.image_size // self.patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, length, dim))

        # Latent
        self.to_latent = nn.Identity()
        # encoder layers
        self.blocks = nn.Sequential(*[
            Block(
                dim=self.dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                proj_drop=proj_drop_rate,
                attn_drop=attn_drop_rate,
            )
            for i in range(depth)])
        # Output head
        self.output_head = output_head(dim, num_classes)

    def forward(self, x: Tensor):
        # Patch embedding
        b, c, h, w = x.shape
        x = self.to_patch_embedding(x)
        # x = self.norm(x)
        # Shape
        b, n, _ = x.shape
        # Cls tokens
        cls_tokens = repeat(self.cls_token, "() n d -> b n d", b=b)
        # Concatenate
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        # Forward pass with the layers
        x = self.blocks(x)
        # return only cls token
        x = x[:, 0, :]
        # x = x.mean(1)
        # Latent
        x = self.to_latent(x)
        # Output head with the cls tokens
        # return self.output_head(x)
        return x


class Vit_2patch(nn.Module):

    def __init__(
            self,
            dim: int,
            num_heads: int = None,
            patch_s: int = 1,
            channels: int = 3,
            num_classes: int=None,
            dropout: float = 0.1,
            depth: int = 12,
            mlp_ratio: float = 4.,
            qkv_bias: bool = True,
            qk_norm: bool = False,
            proj_drop_rate: float = 0.,
            attn_drop_rate: float = 0.,
    ):
        super().__init__()
        self.dim = dim
        self.patch_s = patch_s
        self.channels = channels
        self.dropout = nn.Dropout(dropout)
        self.depth = depth
        self.norm = nn.LayerNorm(dim)
        self.a = 9//self.patch_s
        patch_dim = channels * self.patch_s * 9
        self.l1 = nn.Linear(patch_dim, dim)
        self.l2 = nn.Linear(patch_dim, dim)

        # pos_embed
        length = self.a
        self.pos_embed1 = nn.Parameter(torch.zeros(1, length+1, dim))
        self.pos_embed2 = nn.Parameter(torch.zeros(1, length+1, dim))

        # class token
        self.cls_token1 = nn.Parameter(torch.randn(1, 1, dim))
        self.cls_token2 = nn.Parameter(torch.randn(1, 1, dim))

        # Latent
        self.to_latent = nn.Identity()
        # encoder layers
        self.blocks1 = nn.Sequential(*[
            Block(
                dim=self.dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                proj_drop=proj_drop_rate,
                attn_drop=attn_drop_rate,
            )
            for _ in range(depth)])
        # encoder layers
        self.blocks2 = nn.Sequential(*[
            Block(
                dim=self.dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                proj_drop=proj_drop_rate,
                attn_drop=attn_drop_rate,
            )
            for _ in range(depth)])
        # Output head
        self.output_head = output_head(dim, num_classes)

    def forward(self, x: Tensor):
        # Patch embedding
        b, c, h, w = x.shape
        # Cls tokens
        cls_tokens1 = repeat(self.cls_token1, "() n d -> b n d", b=b)
        cls_tokens2 = repeat(self.cls_token2, "() n d -> b n d", b=b)
        # patch1
        x1 = x.reshape(b, c, self.a, self.patch_s, 9)
        x1 = x1.permute(0, 2, 1, 3, 4)
        x1 = x1.reshape(b, self.a, -1)
        x1 = self.l1(x1)
        x1 = torch.cat((cls_tokens1, x1), dim=1)
        x1 = self.dropout(x1)

        # patch2
        x2 = x.permute(0, 1, 3, 2)
        x2 = x2.reshape(b, c, self.a, self.patch_s, 9)
        x2 = x2.permute(0, 2, 1, 3, 4)
        x2 = x2.reshape(b, self.a, -1)
        x2 = self.l2(x2)
        x2 = torch.cat((cls_tokens2, x2), dim=1)
        x2 = self.dropout(x2)

        # Shape
        b, n, _ = x2.shape
        x1 = x1 + self.pos_embed1
        x2 = x2 + self.pos_embed2

        # Forward pass with the layers
        x1 = self.blocks1(x1)
        x2 = self.blocks2(x2)
        # return only cls token
        x1 = x1[:, 0, :]
        x2 = x2[:, 0, :]
        x = x1 + x2
        # x = x2
        # x = x.mean(1)
        # Latent
        x = self.to_latent(x)
        # Output head with the cls tokens
        # return self.output_head(x)
        return x


class Vit1(nn.Module):

    def __init__(
            self,
            dim: int,
            num_heads: int = None,
            image_size: int = 224,
            patch_size: int = 16,
            channels: int = 3,
            dropout: float = 0.1,
            depth: int = 12,
            mlp_ratio: float = 4.,
            qkv_bias: bool = True,
            qk_norm: bool = False,
            proj_drop_rate: float = 0.,
            attn_drop_rate: float = 0.,

    ):
        super().__init__()
        self.dim = dim
        self.image_size = image_size
        self.patch_size = patch_size
        self.channels = channels
        self.dropout = dropout
        self.depth = depth
        self.norm = nn.LayerNorm(dim)
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)
        patch_dim = channels * patch_height * patch_width
        self.conv2d_1 = nn.Conv2d(in_channels=channels, out_channels=self.patch_size * self.patch_size * self.channels,
                                  kernel_size=self.patch_size, stride=3)
        # self.to_patch_embedding = nn.Sequential(
        #     Rearrange(
        #         "b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
        #         p1=patch_height,
        #         p2=patch_height,
        #     ),
        #     nn.Linear(patch_dim, dim),
        # )
        # Dropout
        self.dropout = nn.Dropout(dropout)
        # class token
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))

        # pos_embed
        # length = 1+(self.image_size//self.patch_size)**2
        self.pos_embed = nn.Parameter(torch.zeros(1, 5, dim))

        self.projection = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.BatchNorm1d(2 * dim),
            nn.ReLU(),
            nn.Linear(2 * dim, dim)
        )
        # Latent
        self.to_latent = nn.Identity()
        # encoder layers
        self.blocks = nn.Sequential(*[
            Block(
                dim=self.dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                proj_drop=proj_drop_rate,
                attn_drop=attn_drop_rate,
            )
            for i in range(depth)])
        # Output head
        self.pro_head = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.BatchNorm1d(2 * dim),
            nn.ReLU(),
            nn.Linear(2 * dim, dim)
        )
        self.l = nn.Linear(self.patch_size * self.patch_size * self.channels, dim)

    def patch(self, x):
        x = self.conv2d_1(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.l(x)
        return x

    def forward(self, x: Tensor):
        # Patch embedding
        b, c, h, w = x.shape

        x = self.patch(x)
        x = self.norm(x)
        # Shape
        b, n, _ = x.shape
        # Cls tokens
        cls_tokens = repeat(self.cls_token, "() n d -> b n d", b=b)
        # Concatenate
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        # pro = self.projection(x.mean(1))
        # Forward pass with the layers
        x = self.blocks(x)
        # return only cls token
        x = x[:, 0, :]
        # x = x.mean(1)
        # Latent
        x = self.to_latent(x)
        # Output head with the cls tokens
        return self.pro_head(x)


class Vim(nn.Module):

    def __init__(
            self,
            dim: int,
            dt_rank: Union[int, str] = 'auto',
            dim_inner: int = None,
            d_state: int = None,
            num_classes: int = None,
            image_size: int = 224,
            patch_size: int = 16,
            channels: int = 3,
            dropout: float = 0.1,
            depth: int = 12,
            *args,
            **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.dt_rank = dt_rank
        self.dim_inner = dim_inner
        self.d_state = d_state
        self.num_classes = num_classes
        self.image_size = image_size
        self.patch_size = patch_size
        self.channels = channels
        self.depth = depth
        self.dropout = nn.Dropout(dropout)
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)
        patch_dim = channels * patch_height * patch_width

        self.to_patch_embedding = nn.Sequential(
            Rearrange(
                "b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
                p1=patch_height,
                p2=patch_height,
            ),
            nn.Linear(patch_dim, dim),
        )
        # projection
        self.projection = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.BatchNorm1d(2 * dim),
            nn.ReLU(),
            nn.Linear(2 * dim, dim)
        )
        # Dropout
        self.dropout = nn.Dropout(dropout)

        # class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))

        # pos_embed
        length = (self.image_size // self.patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, length, dim))

        # Latent
        self.to_latent = nn.Identity()

        # encoder layers
        self.layers = nn.ModuleList()

        # Append the encoder layers
        for _ in range(depth):
            self.layers.append(
                vMambaBlock(
                    d_model=dim,
                    d_inner=dim_inner,
                    dt_rank=dt_rank,
                    d_state=d_state,
                    *args,
                    **kwargs,
                )
            )

        # Output head
        self.output_head = output_head(dim, num_classes)

    def forward(self, x: Tensor):
        # Patch embedding
        b, c, h, w = x.shape

        x = self.to_patch_embedding(x)
        # print(f"Patch embedding: {x.shape}")

        # Shape
        b, n, _ = x.shape

        # Cls tokens
        # cls_tokens = repeat(self.cls_token, "() n d -> b n d", b=b)
        # print(f"Cls tokens: {cls_tokens.shape}")

        # pro = self.projection(cls_tokens.squeeze())

        # pro = self.projection(x.mean(1))
        # Concatenate
        # x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embed

        # Forward pass with the layers
        for layer in self.layers:
            x = layer(x)
        x = self.dropout(x)
        # # return only cls token
        # x = x[:, 0, :]
        # 取平均
        x = x.mean(1)

        # pro = self.projection(x)
        # Latent
        x = self.to_latent(x)

        # Output head with the cls tokens
        return self.output_head(x)


class Vim_2patch(nn.Module):

    def __init__(
            self,
            dim: int,
            dt_rank: Union[int, str] = 'auto',
            dim_inner: int = None,
            d_state: int = None,
            num_classes: int = None,
            channels: int = 3,
            dropout: float = 0.1,
            depth: int = 12,
            patch_s: int = 1,
            *args,
            **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.dt_rank = dt_rank
        self.dim_inner = dim_inner
        self.d_state = d_state
        self.num_classes = num_classes
        self.channels = channels
        self.dropout = nn.Dropout(dropout)
        self.depth = depth

        self.patch_s = patch_s
        self.a = 9 // self.patch_s
        patch_dim = channels * self.patch_s * 9
        self.l1 = nn.Linear(patch_dim, dim)
        self.l2 = nn.Linear(patch_dim, dim)

        # pos_embed
        length = self.a
        self.pos_embed1 = nn.Parameter(torch.zeros(1, length, dim))
        self.pos_embed2 = nn.Parameter(torch.zeros(1, length, dim))

        # Latent
        self.to_latent = nn.Identity()

        # encoder layers
        self.layers1 = nn.ModuleList()

        # Append the encoder layers
        for _ in range(depth):
            self.layers1.append(
                vMambaBlock(
                    d_model=dim,
                    d_inner=dim_inner,
                    dt_rank=dt_rank,
                    d_state=d_state,
                    *args,
                    **kwargs,
                )
            )
        # encoder layers
        self.layers2 = nn.ModuleList()

        # Append the encoder layers
        for _ in range(depth):
            self.layers2.append(
                vMambaBlock(
                    d_model=dim,
                    d_inner=dim_inner,
                    dt_rank=dt_rank,
                    d_state=d_state,
                    *args,
                    **kwargs,
                )
            )

        # Output head
        self.output_head = output_head(dim, num_classes)

    def forward(self, x: Tensor):
        # Patch embedding
        b, c, h, w = x.shape

        # patch1
        x1 = x.reshape(b, c, self.a, self.patch_s, 9)
        x1 = x1.permute(0, 2, 1, 3, 4)
        x1 = x1.reshape(b, self.a, -1)
        x1 = self.l1(x1)


        # patch2
        x2 = x.permute(0, 1, 3, 2)
        x2 = x2.reshape(b, c, self.a, self.patch_s, 9)
        x2 = x2.permute(0, 2, 1, 3, 4)
        x2 = x2.reshape(b, self.a, -1)
        x2 = self.l2(x2)


        # Shape
        b, n, _ = x2.shape
        x1 = x1 + self.pos_embed1
        x2 = x2 + self.pos_embed2

        # Forward pass with the layers
        for layer in self.layers1:
            x1 = layer(x1)
        x1 = self.dropout(x1)
        # Forward pass with the layers
        for layer in self.layers2:
            x2 = layer(x2)
        x2 = self.dropout(x2)

        x1_ = x1
        x2_ = x2
        # 取平均
        y1 = x1.mean(1)
        y2 = x2.mean(1)
        y = y1 + y2
        # x = x2
        # Latent
        y = self.to_latent(y)
        # Output head with the cls tokens
        # return x1_, x2_, self.output_head(y)
        return self.output_head(y)
        # return y


class vMambaBlock(nn.Module):
    def __init__(self, d_model, d_inner, d_conv=4, dt_rank='auto', d_state=16, bias=False, conv_bias=True):
        """A single Mamba block, as described in Figure 3 in Section 3.4 in the Mamba paper [1]."""
        super().__init__()
        self.d_inner = d_inner
        self.d_model = d_model
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=bias)

        self.conv1d_forward = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=d_inner,
            padding=d_conv - 1,
        )

        # x_proj takes in `x` and outputs the input-specific Δ, B, C
        self.x_proj = nn.Linear(d_inner, self.dt_rank + d_state * 2, bias=False)

        # dt_proj projects Δ from dt_rank to d_in
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        A = repeat(torch.arange(1, d_state + 1), 'n -> d n', d=d_inner)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=bias)
        self.norm = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp_l_in = nn.Linear(d_model, d_inner * 2, bias=bias)
        self.mlp_l_out = nn.Linear(d_inner, d_model, bias=bias)

    def forward(self, x):
        """Mamba block forward. This looks the same as Figure 3 in Section 3.4 in the Mamba paper [1].

        Args:
            x: shape (b, l, d)    (See Glossary at top for definitions of b, l, d_in, n...)

        Returns:
            output: shape (b, l, d)

        Official Implementation:
            class Mamba, https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py#L119
            mamba_inner_ref(), https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py#L311

        """
        (b, l, d) = x.shape
        res = x
        # Normalization
        x = self.norm(x)

        x_and_z = self.in_proj(x)  # shape (b, l, 2 * d_in)
        (x, z) = x_and_z.split(split_size=[self.d_inner, self.d_inner], dim=-1)

        x = rearrange(x, 'b l d_in -> b d_in l')
        # x = x.flip(2)      TODO  ???????????????正向模型学不到东西，反向后准确率疯涨？？？？？？？？？？？？？？？
        # TODO  原因： 正向的时候只取了额外加进去的class token去分类，导致模型学不到任何东西；在正向的时候不用token，而采用全局平均，准确率大幅提升
        x_forward = self.conv1d_forward(x)[:, :, :l]

        x_forward = rearrange(x_forward, 'b d_in l -> b l d_in')

        x_forward = F.silu(x_forward)

        y_forward = self.ssm(x_forward)

        y_forward = y_forward * F.silu(z)

        output1 = self.out_proj(y_forward)
        out1 = output1 + res

        # res2 = out1
        # x2 = self.norm2(out1)
        # output2 = self.mlp_block(x2)
        # out = output2 + res2

        return out1

    # def mlp_block(self, x):
    #     x_and_z = self.mlp_l_in(x)
    #     (x, z) = x_and_z.split(split_size=[self.d_inner, self.d_inner], dim=-1)
    #     x = x * F.gelu(z)
    #     out = self.mlp_l_out(x)
    #     return out

    def ssm(self, x):
        """Runs the SSM. See:
            - Algorithm 2 in Section 3.2 in the Mamba paper [1]
            - run_SSM(A, B, C, u) in The Annotated S4 [2]

        Args:
            x: shape (b, l, d_in)    (See Glossary at top for definitions of b, l, d_in, n...)

        Returns:
            output: shape (b, l, d_in)

        Official Implementation:
            mamba_inner_ref(), https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py#L311

        """
        (d_in, n) = self.A_log.shape

        # Compute ∆ A B C D, the state space parameters.
        #     A, D are input independent (see Mamba paper [1] Section 3.5.2 "Interpretation of A" for why A isn't selective)
        #     ∆, B, C are input-dependent (this is a key difference between Mamba and the linear time invariant S4,
        #                                  and is why Mamba is called **selective** state spaces)

        A = -torch.exp(self.A_log.float())  # shape (d_in, n)
        D = self.D.float()

        x_dbl = self.x_proj(x)  # (b, l, dt_rank + 2*n)

        (delta, B, C) = x_dbl.split(split_size=[self.dt_rank, n, n],
                                    dim=-1)  # delta: (b, l, dt_rank). B, C: (b, l, n)
        delta = F.softplus(self.dt_proj(delta))  # (b, l, d_in)

        y = self.selective_scan(x, delta, A, B, C, D)  # This is similar to run_SSM(A, B, C, u) in The Annotated S4 [2]

        return y

    def selective_scan(self, u, delta, A, B, C, D):
        """Does selective scan algorithm. See:
            - Section 2 State Space Models in the Mamba paper [1]
            - Algorithm 2 in Section 3.2 in the Mamba paper [1]
            - run_SSM(A, B, C, u) in The Annotated S4 [2]

        This is the classic discrete state space formula:
            x(t + 1) = Ax(t) + Bu(t)
            y(t)     = Cx(t) + Du(t)
        except B and C (and the step size delta, which is used for discretization) are dependent on the input x(t).

        Args:
            u: shape (b, l, d_in)    (See Glossary at top for definitions of b, l, d_in, n...)
            delta: shape (b, l, d_in)
            A: shape (d_in, n)
            B: shape (b, l, n)
            C: shape (b, l, n)
            D: shape (d_in,)

        Returns:
            output: shape (b, l, d_in)

        Official Implementation:
            selective_scan_ref(), https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py#L86
            Note: I refactored some parts out of `selective_scan_ref` out, so the functionality doesn't match exactly.

        """
        (b, l, d_in) = u.shape
        n = A.shape[1]

        # Discretize continuous parameters (A, B)
        # - A is discretized using zero-order hold (ZOH) discretization (see Section 2 Equation 4 in the Mamba paper [1])
        # - B is discretized using a simplified Euler discretization instead of ZOH. From a discussion with authors:
        #   "A is the more important term and the performance doesn't change much with the simplification on B"
        deltaA = torch.exp(einsum(delta, A, 'b l d_in, d_in n -> b l d_in n'))
        deltaB_u = einsum(delta, B, u, 'b l d_in, b l n, b l d_in -> b l d_in n')

        # Perform selective scan (see scan_SSM() in The Annotated S4 [2])
        # Note that the below is sequential, while the official implementation does a much faster parallel scan that
        # is additionally hardware-aware (like FlashAttention).
        x = torch.zeros((b, d_in, n), device=deltaA.device)
        ys = []
        for i in range(l):
            x = deltaA[:, i] * x + deltaB_u[:, i]
            y = einsum(x, C[:, i, :], 'b d_in n, b n -> b d_in')
            ys.append(y)
        y = torch.stack(ys, dim=1)  # shape (b, l, d_in)

        y = y + u * D

        return y


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        """Gated Root Mean Square Layer Normalization

        Paper: https://arxiv.org/abs/1910.07467
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x, z=None):
        if z is not None:
            x = x * silu(z)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def silu(x):
    """Applies the Sigmoid Linear Unit (SiLU), element-wise.

    Define this manually since torch's version doesn't seem to work on MPS.
    """
    return x * F.sigmoid(x)



