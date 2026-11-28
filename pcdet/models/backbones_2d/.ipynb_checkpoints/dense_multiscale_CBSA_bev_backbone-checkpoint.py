import numpy as np
import torch
import torch.nn as nn
from functools import partial
from ...utils.spconv_utils import replace_feature, spconv
import torch_scatter
import torch.nn.init as init
from torch.nn import functional as F
from einops import rearrange, repeat
import math



class DenseCSBAFusionBackbone(nn.Module):
    def __init__(self, model_cfg, input_channels):
        super().__init__()
        self.model_cfg = model_cfg
        num_filters = self.model_cfg.NUM_FILTERS
        num_upsample_filters = self.model_cfg.NUM_UPSAMPLE_FILTERS
        c_in = sum(num_upsample_filters) if len(num_upsample_filters) > 0 else sum(num_filters)
        self.ConvBlocks1 = ConvBlocks(model_cfg, input_channels)
        self.ConvBlocks2 = ConvBlocks(model_cfg, input_channels)
        self.ConvBlocks3 = ConvBlocks(model_cfg, input_channels)
        # self.ConvBlocks4 = ConvBlocks(model_cfg, input_channels)

        #############
        # # self.ConvFusion43 = ConvFusion(c_in, upsample_stride=2)
        # self.ConvFusion32 = ConvFusion(c_in, upsample_stride=2)
        # self.ConvFusion21 = ConvFusion(c_in, upsample_stride=2)
        self.ConvBlocksout = nn.Sequential(
            nn.Conv2d(c_in, c_in, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_in, eps=1e-3, momentum=0.01),
            nn.ReLU(),
            nn.Conv2d(c_in, c_in, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_in, eps=1e-3, momentum=0.01),
            nn.ReLU(),
        )
        

        #############
        # self.CBSAFusion43 = CBSAFusion(c_in, winsize=[5, 5])
        self.CBSAFusion32 = CBSAFusion(c_in, winsize=[5, 5])
        self.CBSAFusion21 = CBSAFusion(c_in, winsize=[5, 5])


        self.num_bev_features = c_in

    def forward(self, data_dict):
        spatial_features_dict = data_dict['fpn_dense_features']

        #############
        spatial_features1 = spatial_features_dict['x_conv1']
        spatial_features2 = spatial_features_dict['x_conv2']
        spatial_features3 = spatial_features_dict['x_conv3']
        # spatial_features4 = spatial_features_dict['x_conv4']

        spatial_features1 = self.ConvBlocks1(spatial_features1)
        spatial_features2 = self.ConvBlocks2(spatial_features2)
        spatial_features3 = self.ConvBlocks3(spatial_features3)
        # spatial_features4 = self.ConvBlocks4(spatial_features4)

        #############
        # # spatial_features43 = self.ConvFusion43(spatial_features4)
        # # spatial_features3 = spatial_features3 + spatial_features43
        # spatial_features32 = self.ConvFusion32(spatial_features3)
        # spatial_features2 = spatial_features2 + spatial_features32
        # spatial_features21 = self.ConvFusion21(spatial_features2)
        # spatial_features1 = spatial_features1 + spatial_features21
        # spatial_features1 = self.ConvBlocksout(spatial_features1)

        #############
        # spatial_features3 = self.CBSAFusion43(spatial_features4, spatial_features3)
        spatial_features2 = self.CBSAFusion32(spatial_features3, spatial_features2)
        spatial_features1 = self.CBSAFusion21(spatial_features2, spatial_features1)
        spatial_features1 = self.ConvBlocksout(spatial_features1)

        data_dict['spatial_features_2d'] = spatial_features1

        return data_dict

class ConvBlocks(nn.Module):
    def __init__(self, model_cfg, input_channels):
        super().__init__()
        self.model_cfg = model_cfg



        # input_channels = model_cfg.INPUT_CHANNELS
        if self.model_cfg.get('LAYER_NUMS', None) is not None:
            assert len(self.model_cfg.LAYER_NUMS) == len(self.model_cfg.LAYER_STRIDES) == len(
                self.model_cfg.NUM_FILTERS)
            layer_nums = self.model_cfg.LAYER_NUMS
            layer_strides = self.model_cfg.LAYER_STRIDES
            num_filters = self.model_cfg.NUM_FILTERS
        else:
            layer_nums = layer_strides = num_filters = []

        if self.model_cfg.get('UPSAMPLE_STRIDES', None) is not None:
            assert len(self.model_cfg.UPSAMPLE_STRIDES) == len(self.model_cfg.NUM_UPSAMPLE_FILTERS)
            num_upsample_filters = self.model_cfg.NUM_UPSAMPLE_FILTERS
            upsample_strides = self.model_cfg.UPSAMPLE_STRIDES
        else:
            upsample_strides = num_upsample_filters = []

        num_levels = len(layer_nums)


        c_in_list = [input_channels, *num_filters[:-1]]
        self.blocks = nn.ModuleList()
        self.deblocks = nn.ModuleList()
        for idx in range(num_levels):
            cur_layers = [
                nn.ZeroPad2d(1),
                nn.Conv2d(
                    c_in_list[idx], num_filters[idx], kernel_size=3,
                    stride=layer_strides[idx], padding=0, bias=False
                ),
                nn.BatchNorm2d(num_filters[idx], eps=1e-3, momentum=0.01),
                nn.ReLU()
            ]
            for k in range(layer_nums[idx]):
                cur_layers.extend([
                    nn.Conv2d(num_filters[idx], num_filters[idx], kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(num_filters[idx], eps=1e-3, momentum=0.01),
                    nn.ReLU()
                ])
            self.blocks.append(nn.Sequential(*cur_layers))
            if len(upsample_strides) > 0:
                stride = upsample_strides[idx]
                if stride >= 1:
                    self.deblocks.append(nn.Sequential(
                        nn.ConvTranspose2d(
                            num_filters[idx], num_upsample_filters[idx],
                            upsample_strides[idx],
                            stride=upsample_strides[idx], bias=False
                        ),
                        nn.BatchNorm2d(num_upsample_filters[idx], eps=1e-3, momentum=0.01),
                        nn.ReLU()
                    ))
                else:
                    stride = np.round(1 / stride).astype(np.int64)
                    self.deblocks.append(nn.Sequential(
                        nn.Conv2d(
                            num_filters[idx], num_upsample_filters[idx],
                            stride,
                            stride=stride, bias=False
                        ),
                        nn.BatchNorm2d(num_upsample_filters[idx], eps=1e-3, momentum=0.01),
                        nn.ReLU()
                    ))

        c_in = sum(num_upsample_filters) if len(num_upsample_filters) > 0 else sum(num_filters)
        if len(upsample_strides) > num_levels:
            self.deblocks.append(nn.Sequential(
                nn.ConvTranspose2d(c_in, c_in, upsample_strides[-1], stride=upsample_strides[-1], bias=False),
                nn.BatchNorm2d(c_in, eps=1e-3, momentum=0.01),
                nn.ReLU(),
            ))

        self.num_bev_features = c_in

    def forward(self, spatial_features):
        """
        Args:
            data_dict:
                spatial_features
        Returns:
        """

        """
        Args:
            data_dict:
                spatial_features
        Returns:
        """

        ups = []
        ret_dict = {}
        x = spatial_features
        for i in range(len(self.blocks)):
            x = self.blocks[i](x)

            stride = int(spatial_features.shape[2] / x.shape[2])
            ret_dict['spatial_features_%dx' % stride] = x
            if len(self.deblocks) > 0:
                ups.append(self.deblocks[i](x))
            else:
                ups.append(x)

        if len(ups) > 1:
            x = torch.cat(ups, dim=1)
        elif len(ups) == 1:
            x = ups[0]

        if len(self.deblocks) > len(self.blocks):
            x = self.deblocks[-1](x)

        return x


class ConvFusion(nn.Module):
    def __init__(self, c_in, upsample_stride):
        super().__init__()
        # self.deblocks = nn.ModuleList()
        self.deblocks=nn.Sequential(
            nn.Conv2d(c_in, c_in, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_in, eps=1e-3, momentum=0.01),
            nn.ReLU(),
            nn.ConvTranspose2d(c_in, c_in, upsample_stride, stride=upsample_stride, bias=False),
            nn.BatchNorm2d(c_in, eps=1e-3, momentum=0.01),
            nn.ReLU(),
        )

    def forward(self, spatial_features):

        x = self.deblocks(spatial_features)

        return x


class attention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(0.1)
        # self.dropout = nn.Identity()

        # self.norm = nn.Sequential(
        #     nn.BatchNorm1d((dim/heads)),
        #     nn.ReLU(inplace=True)
        # )

    def forward(self, query, key, value, mask_Q=None, mask_KV=None):
        dots = (query @ key.transpose(-1, -2)) * self.scale
        if mask_Q is not None:
            mask_Q = mask_Q.unsqueeze(1).expand(-1, self.heads, -1).unsqueeze(-1)
            dots = dots.masked_fill(mask_Q == 0, -1e9)
        if mask_KV is not None:
            mask_KV = mask_KV.unsqueeze(1).expand(-1, self.heads, -1).unsqueeze(-1)
            dots = dots.masked_fill(mask_KV.transpose(-1, -2) == 0, -1e9)

        attn = self.dropout(self.attend(dots))
        out = attn @ value

        # out = self.norm(out)

        return out, attn


class CBSAFusion(nn.Module):
    def __init__(self, c_in, winsize = [5,5]):
        super().__init__()
        self.winsize = winsize
        self.head = 8
        dim = c_in
        self.Down_att_block = attention(dim, 8, dim // 8)
        self.UP_att_block = attention(dim, 8, dim // 8)

        # FFN_block_list.append(ISTA(dim, dim))

        self.deblocks = nn.Sequential(
            nn.Conv2d(c_in, c_in, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_in, eps=1e-3, momentum=0.01),
            nn.ReLU(),
            nn.Conv2d(c_in, c_in, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_in, eps=1e-3, momentum=0.01),
            nn.ReLU(),
            # nn.Identity()
        )


    def forward(self, spatial_features_down, spatial_features_up):

        b,dim,h_down,w_down = spatial_features_down.shape
        c = int(dim/self.head)
        patch_down = rearrange(
            spatial_features_down,
            'b (c head) (h a) (w b2) -> (b h w) head (a b2) c',
            a=self.winsize[0], b2=self.winsize[1], head=self.head
        )

        b, dim, h_up, w_up = spatial_features_up.shape
        rate = int(h_up/h_down)
        patch_up = rearrange(
            spatial_features_up,
            'b (c head) (h a) (w b2) -> (b h w) head (a b2) c',
            a=self.winsize[0]*rate, b2=self.winsize[1]*rate, head=self.head
        )

        src_Extraction, attn_Broadcast = self.Down_att_block(patch_down, patch_up, patch_up)
        src_Contraction, _ = self.UP_att_block(src_Extraction, src_Extraction, src_Extraction)
        src_Broadcast = attn_Broadcast.transpose(-1, -2) @ src_Contraction


        spatial_features = rearrange(
            src_Broadcast,
            '(b h w) head (a b2) c -> b (c head) (h a) (w b2)',
            a=self.winsize[0]*rate, b2=self.winsize[1]*rate, head=self.head, c=c, b=b,
            w=int(w_down / self.winsize[1]), h=int(h_down / self.winsize[0])
        )


        x = self.deblocks(spatial_features)+spatial_features_up

        return x



def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return torch.nn.functional.relu
    if activation == "gelu":
        return torch.nn.functional.gelu
    if activation == "glu":
        return torch.nn.functional.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")

