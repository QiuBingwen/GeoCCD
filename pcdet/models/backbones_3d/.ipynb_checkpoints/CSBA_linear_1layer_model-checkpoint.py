from functools import partial
import math
import numpy as np
import torch
import torch.nn as nn
import torch_scatter
from torch.nn import functional as F
from ...utils.spconv_utils import replace_feature, spconv
# from ...pointops.functions.pointops import KNNQuery
from einops import rearrange, repeat
import torch.nn.init as init

# from .show_points import show_voxel, show_voxel_win

# knnquery = KNNQuery.apply

# from torch_geometric.nn import PointGNNConv
from torch_cluster import knn_graph, knn
from typing import Optional

import torch
from torch import Tensor

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import reset
from torch_geometric.typing import Adj

from .hilbert import encode as hilbert_encode_
from torch_geometric.utils import softmax as pyg_softmax


def hilbert_encode(grid_coord: torch.Tensor, depth: int = 16, num_dims=3):
    return hilbert_encode_(grid_coord, num_dims=num_dims, num_bits=depth)


# @torch.inference_mode()
def encode(grid_coord, batch=None, depth=16, order="z", num_dims=3):
    assert order in {"z", "z-trans", "hilbert", "hilbert-trans"}

    if order == "hilbert":
        code = hilbert_encode(grid_coord, depth=depth, num_dims=num_dims)
    elif order == "hilbert-trans":
        if num_dims == 3:
            code = hilbert_encode(grid_coord[:, [1, 0, 2]], depth=depth, num_dims=num_dims)
        elif num_dims == 2:
            code = hilbert_encode(grid_coord[:, [1, 0]], depth=depth, num_dims=num_dims)
    else:
        raise NotImplementedError
    if batch is not None:
        batch = batch.long()
        code = batch << depth * 3 | code

    # order = torch.argsort(code)
    # inverse = torch.zeros_like(order).scatter_(
    #     dim=1,
    #     index=order,
    #     src=torch.arange(0, code.shape[1], device=order.device).repeat(
    #         code.shape[0], 1
    #     ),
    # )
    return code


class WeightWinMerging3D(nn.Module):
    def __init__(self, dim, out_dim=-1, down_scale=[2, 2, 2], norm_layer=nn.LayerNorm, diffusion=False, diff_scale=0.2):
        super().__init__()
        self.dim = dim

        self.mlp = nn.Sequential(
            # nn.Linear(dim, dim),
            # nn.ReLU(),
            nn.LayerNorm(dim),
            # nn.ReLU(),
            nn.Identity()
        )

        # self.sigmoid = nn.Sigmoid()
        self.down_scale = down_scale
        self.diffusion = diffusion
        self.diff_scale = diff_scale

        self.num_points = 6  # 3

    def forward(self, spatial_shape, x_feat, x_coords, min_P=0.1):
        x_feat = self.mlp(x_feat)
        d, h, w = spatial_shape
        down_scale = self.down_scale
        selected_diffusion_coords_list = []
        selected_diffusion_feats_list = []
        x_feat_att = x_feat.clone().mean(-1)
        batch_size = int(x_coords[:, 0].max() + 1)

        for i in range(batch_size):
            mask = x_coords[:, 0] == i
            features_copy = x_feat[mask].clone()
            coords_copy = x_coords[mask].clone()
            features_att = x_feat_att[mask].clone()
            features_att = features_att - features_att.min()
            P_max = features_att.max()
            pthreshold = P_max * min_P
            min_P_mask = features_att >= pthreshold

            selected_diffusion_feats_list.append(features_copy[min_P_mask].clone())
            selected_diffusion_coords_list.append(coords_copy[min_P_mask].clone())

        coords = torch.cat(selected_diffusion_coords_list)
        final_diffusion_feats = torch.cat(selected_diffusion_feats_list)

        # 计算窗口索引
        batch_idx = coords[:, 0]
        z_coord = coords[:, 1]
        y_coord = coords[:, 2]
        x_coord = coords[:, 3]

        scale_wx = math.ceil(d / down_scale[0])
        scale_wy = math.ceil(w / down_scale[1])
        scale_wz = math.ceil(h / down_scale[2])
        scale_wxyz = scale_wx * scale_wy * scale_wz

        wx = x_coord // down_scale[0]
        wy = y_coord // down_scale[1]
        wz = z_coord // down_scale[2]

        win_id = wx + wy * scale_wx + wz * scale_wx * scale_wy + batch_idx * scale_wx * scale_wy * scale_wz
        feat_att = final_diffusion_feats.clone().mean(-1)
        feat_att = feat_att - feat_att.min()

        feat_att_sort1, feat_idx_sort = feat_att.sort(stable=True, descending=True)
        win_id_sort1 = win_id[feat_idx_sort]
        win_id_sort2, win_idx_sort = win_id_sort1.sort(stable=True, descending=True)
        feat_att_sort2 = feat_att_sort1[win_idx_sort]
        idx_sort = feat_idx_sort[win_idx_sort]
        idx_sort_back = torch.empty_like(idx_sort)
        idx_sort_back = idx_sort_back.scatter_(dim=0, index=idx_sort,
                                               src=torch.arange(idx_sort.size(0), device=idx_sort.device,
                                                                dtype=idx_sort.dtype))

        #################################
        xyz = coords[:, 1:].float()
        batch = coords[:, 0:1].float()
        weight = feat_att.float()

        # 每个体素所属窗口编号
        unique_win, inverse = torch.unique(win_id, return_inverse=True)

        num_win = unique_win.numel()
        #
        # inverse_back = torch.empty_like(inverse)
        # inverse_back = inverse_back.scatter_(dim=0, index=inverse, src=torch.arange(inverse.size(0), device=inverse.device, dtype=inverse.dtype))

        weighted_sum = torch.zeros(num_win, 3, device=coords.device, dtype=torch.float)
        weighted_sum.scatter_add_(0, inverse[:, None].expand(-1, 3), xyz * weight[:, None])  # 计算 Σ(w*x)

        weight_sum = torch.zeros(num_win, device=coords.device, dtype=torch.float)
        weight_sum.scatter_add_(0, inverse, weight)  # 计算 Σw

        weight_sum = weight_sum.clamp(min=1e-6)  # 防止除0
        center = weighted_sum / weight_sum[:, None]  # 加权重心

        feat_sum = torch.zeros(num_win, self.dim, device=coords.device, dtype=torch.float)
        feat_sum.scatter_add_(0, inverse[:, None].expand(-1, self.dim), final_diffusion_feats)  # 计算 均值

        # batch_sum = torch.zeros(num_win, 1, device=coords.device, dtype=torch.float)
        # batch_sum.scatter_add_(0, inverse[:, None].expand(-1, 1), batch)  # 计算 Σ(w*x)
        # add_sum = torch.zeros(num_win, 1, device=coords.device, dtype=torch.float)
        # add_ones = torch.ones(batch.numel(), 1, device=coords.device, dtype=torch.float)
        # add_sum.scatter_add_(0, inverse[:, None].expand(-1, 1), add_ones)  # 计算 Σ(w*x)
        #
        # batch_new = batch_sum / add_sum
        # feat_center = feat_sum  # / add_sum
        #
        # coords_center = torch.cat([batch_new, center], dim=1)

        coords_center = coords.clone()
        coords_center[:, 1:] = center[inverse]
        # feat_center = final_diffusion_feats.clone().float()
        feat_center = feat_sum[inverse]

        mask_winid_itv1 = win_id_sort2 == win_id_sort2
        mask_winid_itv1[1:] = win_id_sort2[1:] == win_id_sort2[0:-1]
        mask_winid_itv1[0:1] = False
        mask_winid_itv1 = ~mask_winid_itv1

        mask = mask_winid_itv1[idx_sort_back]

        return feat_center[mask].contiguous(), coords_center[mask]
        #################################
        # mask_winid_itv1 = win_id_sort2 == win_id_sort2
        # mask_winid_itv1[1:] = win_id_sort2[1:] == win_id_sort2[0:-1]
        # mask_winid_itv1[0:1] = False
        # # mask_winid_itv1 = mask_winid_itv1
        # mask_winid_itv2 = win_id_sort2 == win_id_sort2
        # mask_winid_itv2[2:] = win_id_sort2[2:] == win_id_sort2[0:-2]
        # mask_winid_itv2[0:2] = False
        # mask_winid_itv2 = ~mask_winid_itv2
        # mask_winid = mask_winid_itv1 * mask_winid_itv2
        # mask_winid_2 = mask_winid.clone()
        # mask_winid_2[0:-1] = mask_winid[1:]
        # mask_winid_2[-1] = mask_winid[0]
        # mask_winid_sort_back = mask_winid_2[idx_sort_back]
        # feat_merge = final_diffusion_feats[:-1][mask_winid_sort_back[1:]]
        # coords_merge = coords[:-1][mask_winid_sort_back[1:]]

        # return torch.cat([feat_center, feat_merge], dim=0).contiguous(), torch.cat([coords_center, coords_merge], dim=0)


class ISTA(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(dim, dim))
        with torch.no_grad():
            init.kaiming_uniform_(self.weight)
        self.step_size = 0.1
        self.lambd = 0.1

        self.normout = nn.LayerNorm(dim)

    def forward(self, skip_features, x):
        # compute D^T * D * x
        # x = x_features+x
        x1 = F.linear(x, self.weight, bias=None)
        grad_1 = F.linear(x1, self.weight.t(), bias=None)
        # compute D^T * x
        grad_2 = F.linear(x, self.weight.t(), bias=None)
        # compute negative gradient update: step_size * (D^T * x - D^T * D * x)
        grad_update = self.step_size * (grad_2 - grad_1) - self.step_size * self.lambd

        output = F.relu(x + grad_update)
        # if skip_features:
        output = self.normout(skip_features + output)
        return output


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


class FlatWinMap(nn.Module):
    def __init__(
            self,
            window_shape,
            group_size,
            shift,
            win_version='v2'
    ) -> None:
        super().__init__()
        self.window_shape = window_shape
        self.group_size = group_size
        self.win_version = win_version
        self.shift = shift

    # @torch.inference_mode()
    def forward(self, x):

        indices = x.indices  # [N, 4]
        features = x.features  # [N, C]
        device = indices.device
        spatial_shape = x.spatial_shape
        batch_size = x.batch_size
        spatial_xyz = spatial_shape[0] * spatial_shape[1] * spatial_shape[2]

        depth = int(400).bit_length()
        code1 = encode(indices[:, 1:][:, [1, 2]], batch=indices[:, 0], depth=depth, order="hilbert", num_dims=2).long()
        _, order_x = torch.sort(code1)

        code2 = encode(indices[:, 1:][:, [1, 2]], batch=indices[:, 0], depth=depth, order="hilbert-trans",
                       num_dims=2).long()
        _, order_y = torch.sort(code2)

        # 按排序后的顺序重排 indices 和 features
        o_b = [0]
        o_p = [0]
        patch_batch_indices = indices[:, 0].clone()
        for i in range(x.batch_size):
            mask = indices[:, 0] == i
            b = int(mask.sum())
            o_b.append(o_b[i] + b)
            p_b = math.ceil(b / self.group_size)
            p = o_p[i] + p_b
            o_p.append(p)
            p_share = b // p_b
            p_unq = b % p_b
            p_list = torch.full((p_b + 1,), p_share)
            p_list[1:p_unq + 1] += 1
            p_list[0] = 0
            p_list = p_list.cumsum(dim=0)
            patch_batch_indices_b = patch_batch_indices[mask]
            p_pre = o_p[i]
            for m in range(p_b):
                patch_batch_indices_b[p_list[m]:p_list[m + 1]] = p_pre + m
            patch_batch_indices[mask] = patch_batch_indices_b

        return order_x, order_y, patch_batch_indices, o_p


class PositionEmbeddingLearned(nn.Module):
    """
    Absolute pos embedding, learned.
    """

    def __init__(self, input_channel, num_pos_feats):
        super().__init__()
        self.position_embedding_head = nn.Sequential(
            nn.Linear(input_channel, num_pos_feats),
            nn.BatchNorm1d(num_pos_feats),
            nn.ReLU(inplace=True),
            nn.Linear(num_pos_feats, num_pos_feats),
            nn.BatchNorm1d(num_pos_feats),
            nn.ReLU(inplace=True)
        )

    def forward(self, xyz):
        position_embedding = self.position_embedding_head(xyz)
        return position_embedding


class SparseBasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, norm_fn=None, downsample=None, indice_key=None):
        super(SparseBasicBlock, self).__init__()

        assert norm_fn is not None
        bias = norm_fn is not None
        # bias=False
        self.conv1 = spconv.SubMConv3d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = replace_feature(out, self.bn1(out.features))
        out = replace_feature(out, self.relu(out.features))

        out = self.conv2(out)
        out = replace_feature(out, self.bn2(out.features))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = replace_feature(out, out.features + identity.features)
        out = replace_feature(out, self.relu(out.features))

        return out


class CSBA_U_block(nn.Module):
    def __init__(self, dim, down_scale_list, layers):
        super().__init__()

        self.down_scale_list = down_scale_list.copy()
        self.down_scale_list.insert(0, [1, 1,1])

        norm_fn = partial(nn.LayerNorm)

        # self.sub_conv = spconv.SparseSequential(
        #     spconv.SubMConv3d(dim, dim, 3, bias=False, indice_key='subm'),
        #     nn.LayerNorm(dim),
        #     nn.GELU(),
        #     spconv.SubMConv3d(dim, dim, 3, bias=False, indice_key='subm'),
        #     nn.LayerNorm(dim),
        #     nn.GELU(),
        #     nn.Dropout(0.1)
        # )

        norm_fn_spconv = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        self.sub_conv = spconv.SparseSequential(
            SparseBasicBlock(dim, dim, norm_fn=norm_fn_spconv),
            SparseBasicBlock(dim, dim, norm_fn=norm_fn_spconv),
            # nn.Identity()
        )

        # self.proj = GNN_FFN(auto_offset_MLP_depth_list=[dim + 3, 64, 3],
        #                     edge_MLP_depth_list=[dim + 3, dim, dim],
        #                     update_MLP_depth_list=[dim, dim, dim],
        #                     attn_MLP_depth_list=[dim * 2 + 3, 64, 1],
        #                     graph_net_layers=2, query_k=9, ball_range=5)
        # self.pos_emb_layer = PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim)

        proj_block_pre_list = []
        proj_block_post_list = []
        Down_att_block_list = []
        UP_att_block_list = []
        FFN_block_list = []
        Down_block_list = []
        self.pos_emb_list_cross_pre = nn.ModuleList()
        self.pos_emb_list_cross_post = nn.ModuleList()

        self.respos_emb_list_cross_pre = nn.ModuleList()
        self.respos_emb_list_cross_post = nn.ModuleList()

        self.pos_emb_list_self = nn.ModuleList()

        diffusion_l = [False, False, False, False]

        self.layers = layers
        self.dim = dim

        for i in range(layers):
            Down_block_list.append(WeightWinMerging3D(dim, dim, down_scale=down_scale_list[i], norm_layer=norm_fn,
                                                      diffusion=diffusion_l[i], diff_scale=False))
            # Down_block_list.append(PatchMerging3D(self.dim, self.dim, down_scale=[2, 2, 2], norm_layer=norm_fn,
            #                                       diffusion=False, diff_scale=0.2))

            self.pos_emb_list_cross_pre.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))
            self.pos_emb_list_cross_post.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))
            # self.pos_emb_list_self.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))

            # self.respos_emb_list_cross_pre.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))
            # self.respos_emb_list_cross_post.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))

            proj_block_pre_list.append(spconv.SparseSequential(
                SparseBasicBlock(dim, dim, norm_fn=norm_fn_spconv),
                SparseBasicBlock(dim, dim, norm_fn=norm_fn_spconv),
                nn.Identity()
            ))
            proj_block_post_list.append(spconv.SparseSequential(
                # SparseBasicBlock(dim, dim, norm_fn=norm_fn_spconv),
                # SparseBasicBlock(dim, dim, norm_fn=norm_fn_spconv),
                nn.Identity()
            ))

            Down_att_block_list.append(attention(dim, 8, dim // 8))
            UP_att_block_list.append(attention(dim, 8, dim // 8))
            # FFN_block_list.append(FFN(dim, dim))
            FFN_block_list.append(ISTA(dim, dim))

        self.proj_pre_blocks = nn.ModuleList(proj_block_pre_list)
        self.proj_post_blocks = nn.ModuleList(proj_block_post_list)

        # self.proj_pre_blocks = proj_block_pre_list
        # self.proj_post_blocks = proj_block_post_list

        self.Down_att_blocks = nn.ModuleList(Down_att_block_list)
        self.UP_att_blocks = nn.ModuleList(UP_att_block_list)
        self.FFN_blocks = nn.ModuleList(FFN_block_list)
        self.Down_blocks = nn.ModuleList(Down_block_list)

        self.heads = 8
        self.dim_head = dim // self.heads

    def forward(self, x, batch_id, o_p, l_min_P=[0.1, 0.1, 0.1, 0.1]):

        x = self.sub_conv(x)
        batch_size = x.batch_size

        x_src = x.features
        x_croods = x.indices.float()
        x_spatial_shape = x.spatial_shape
        spatial_shape = x.spatial_shape

        # x_src = self.proj(x_src, x_croods)

        # batch2patch
        batch2patch_indices = get_patch_idx(x_croods, o_p)
        batch2patch_l = [batch2patch_indices]
        x_croods[:, 0] = batch2patch_indices

        # patch2batch
        patch2batch_indices = get_batch_idx(x_croods, o_p, batch_id)
        patch2batch_l = [patch2batch_indices]
        patch_index, patch_mask = self.get_patch_and_mask(x_croods)

        # x_l = [x]

        x_src_l = [x_src]
        x_croods_l = [x_croods]
        patch_index_l = [patch_index]
        patch_mask_l = [patch_mask]

        attn_Broadcast_l = []

        # x_l_residue = [x_patch]

        # x_src_post, x_croods_post = self.Down_blocks[0](x.spatial_shape, x_src_pre, x_croods_pre, min_P=0.1)

        # l_min_P = [0, 0, 0, 0]
        for i in range(self.layers):
            # x_pre = x_l[-1]

            x_src_pre = x_src_l[-1]
            x_croods_pre = x_croods_l[-1]

            win_indices_pre, win_mask_pre = patch_index_l[-1], patch_mask_l[-1]
            patch2batch_indices_pre = patch2batch_l[-1]
            batch2patch_indices_pre = batch2patch_l[-1]

            x_croods_pre[:, 0] = patch2batch_indices_pre

            # x_src_pre = self.proj_pre_blocks[i](x_src_pre, x_croods_pre)
            # # x_src_pre = self.proj_pre_blocks[i](x_src_pre)
            # pos_emb_pre = self.get_pos_embed(spatial_shape=spatial_shape, coors=x_croods_pre[:, 1:],
            #                                  embed_layer=self.pos_emb_list_cross_pre[i])
            # x_src_pre = pos_emb_pre + x_src_pre

            divisor_pre = torch.tensor(self.down_scale_list[i], dtype=x_croods_pre.dtype, device=x_croods_pre.device)
            x_croods_pre_sp = x_croods_pre.clone()
            x_croods_pre_sp[:, 1:4] = (x_croods_pre_sp[:, 1:4] // divisor_pre)
            spatial_shape_pre = [math.ceil(x / y) for x, y in zip(x_spatial_shape, self.down_scale_list[i])]
            x_pre = spconv.SparseConvTensor(features=x_src_pre, indices=x_croods_pre_sp.int(), spatial_shape=spatial_shape_pre, batch_size=batch_size)
            x_pre = self.proj_pre_blocks[i](x_pre)
            # x_src_pre, x_croods_pre = x_pre.features.clone(), x_pre.indices.clone().float()
            x_src_pre = x_pre.features.clone()



            x_src_post, x_croods_post = self.Down_blocks[i](x.spatial_shape, x_src_pre, x_croods_pre, min_P=l_min_P[i])


            pos_emb_pre = self.get_pos_embed(spatial_shape=x_spatial_shape, coors=x_croods_pre[:, 1:],
                                             embed_layer=self.pos_emb_list_cross_pre[i])
            x_src_pre = pos_emb_pre + x_src_pre


            divisor_post = torch.tensor(self.down_scale_list[i+1], dtype=x_croods_post.dtype, device=x_croods_post.device)
            x_croods_post_sp = x_croods_post.clone()
            x_croods_post_sp[:, 1:4] = (x_croods_post_sp[:, 1:4] // divisor_post)
            spatial_shape_post = [math.ceil(x / y) for x, y in zip(x_spatial_shape, self.down_scale_list[i+1])]
            x_post = spconv.SparseConvTensor(
                features=x_src_post,
                indices=x_croods_post_sp.int(),
                spatial_shape=spatial_shape_post,
                batch_size=batch_size
            )




            x_post = self.proj_post_blocks[i](x_post)
            # x_src_post, x_croods_post = x_post.features.clone(), x_post.indices.clone().float()
            x_src_post = x_post.features.clone()
            pos_emb_post = self.get_pos_embed(spatial_shape=x_spatial_shape, coors=x_croods_post[:, 1:],
                                              embed_layer=self.pos_emb_list_cross_post[i])
            x_src_post = pos_emb_post + x_src_post

            x_pre_feat = x_src_pre
            x_pre_feat_patch = x_pre_feat[win_indices_pre.long()]
            b, n_pre, c = x_pre_feat_patch.shape
            KV = x_pre_feat_patch.reshape(b, n_pre, self.heads, self.dim_head).permute(0, 2, 1, 3)  # [b, h, n, c/h]

            # batch2patch_indices
            batch2patch_indices_post = get_patch_idx(x_croods_post, o_p)
            batch2patch_l.append(batch2patch_indices_post)
            x_croods_post[:, 0] = batch2patch_indices_post
            # patch2batch_indices
            patch2batch_indices_post = get_batch_idx(x_croods_post, o_p, batch_id)
            patch2batch_l.append(patch2batch_indices_post)

            win_indices_post, win_mask_post = self.get_patch_and_mask(x_croods_post)

            x_post_feat = x_src_post.clone()
            # x_post_feat = self.proj_blocks[i](x_post_feat)

            x_post_feat_patch = x_post_feat[win_indices_post.long()].clone()
            _, n_post, _ = x_post_feat_patch.shape
            Q = x_post_feat_patch.reshape(b, n_post, self.heads, self.dim_head).permute(0, 2, 1, 3)  # [b, h, n1, c/h]

            src_Extraction, attn_Broadcast = self.Down_att_blocks[i](Q, KV, KV, win_mask_post, win_mask_pre)
            src_Extraction = rearrange(src_Extraction, 'b h n k -> b n (h k)')  # [b, n1, c]

            patch_mask_post_plane = win_mask_post.reshape(-1)
            patch_index_post_plane_real = win_indices_post.reshape(-1)[[patch_mask_post_plane == 1]]
            src_Extraction = src_Extraction.reshape(-1, c)[[patch_mask_post_plane == 1]]
            x_post_feat[patch_index_post_plane_real.long()] = src_Extraction

            x_src_post = x_src_post + x_post_feat

            attn_Broadcast_l.append(attn_Broadcast)

            x_src_l.append(x_src_post)
            x_croods_l.append(x_croods_post)

            patch_index_l.append(win_indices_post)
            patch_mask_l.append(win_mask_post)

            # from .show_points import show_voxel, show_voxel_win
            # voxel_coords = x_croods_post
            # addcuncum = torch.ones(voxel_coords.size()[0])
            # energy = torch.cumsum(addcuncum, dim=0)  # voxel在第几个group第几个值
            # # show_voxel(voxel_coords[voxel_coords[:, 0] == 0][:, [2, 3, 1]].detach().float().cpu(), energy[voxel_coords.cpu()[:, 0] == 0]) #
            # show_voxel(voxel_coords[:, [2, 3, 1]].detach().float().cpu(), energy)  #

        for i in range(self.layers):
            # x_post = x_l[-1 - i]

            x_post_feat = x_src_l[-1 - i]
            x_post_croods = x_croods_l[-1 - i]

            attn_Broadcast = attn_Broadcast_l[-1 - i]

            win_indices_post, win_mask_post = patch_index_l[-1 - i], patch_mask_l[-1 - i]

            # pos_emb = self.get_pos_embed(spatial_shape=x_post.spatial_shape, coors=x_post.indices[:, 1:],
            #                              embed_layer=self.pos_emb_list_self[i])
            # x_post = replace_feature(x_post, pos_emb + x_post.features)

            # x_post_feat = x_post.features.clone()
            x_post_feat_patch = x_post_feat[win_indices_post.long()].clone()
            b, n_post, c = x_post_feat_patch.shape
            Q = x_post_feat_patch.reshape(b, n_post, self.heads, self.dim_head).permute(0, 2, 1, 3)  # [b, h, n1, c/h]

            src_Contraction, _ = self.UP_att_blocks[-1 - i](Q, Q, Q, win_mask_post, win_mask_post)

            src_Broadcast = attn_Broadcast.transpose(-1, -2) @ src_Contraction  # [b, h, n2, c/h]
            src_Broadcast = rearrange(src_Broadcast, 'b h n k -> b n (h k)')

            # x_pre = x_l[-2 - i]

            x_pre_feat = x_src_l[-2 - i]
            x_pre_croods = x_croods_l[-2 - i]

            # x_pre = x_l_residue[-2 - i]
            win_indices_pre, win_mask_pre = patch_index_l[-2 - i], patch_mask_l[-2 - i]
            # x_pre_feat = x_pre.features.clone()

            x_pre_feat_clone = x_pre_feat.clone()

            x_pre_feat_patch = x_pre_feat_clone[win_indices_pre.long()].clone()
            x_pre_feat_patch = self.FFN_blocks[-1 - i](x_pre_feat_patch, src_Broadcast)

            patch_mask_pre_plane = win_mask_pre.reshape(-1)
            patch_index_pre_plane_real = win_indices_pre.reshape(-1)[[patch_mask_pre_plane == 1]]
            x_pre_feat_patch = x_pre_feat_patch.reshape(-1, c)[[patch_mask_pre_plane == 1]]
            x_pre_feat_clone[patch_index_pre_plane_real.long()] = x_pre_feat_patch

            x_pre_feat = x_pre_feat_clone

            # x_pre = x_pre.replace_feature(x_pre.features + x_pre_feat)
            # x_pre = x_pre.replace_feature(x_pre_feat)

            x_src_l[-2 - i] = x_pre_feat

        x = x.replace_feature(x_src_l[0])
        return x

    def get_pos_embed(self, spatial_shape, coors, embed_layer, normalize_pos=True):
        '''
        Args:
        coors_in_win: shape=[N, 3], order: z, y, x
        '''
        # [N,]
        window_shape = spatial_shape[::-1]  # spatial_shape:   win_z, win_y, win_x ---> win_x, win_y, win_z

        embed_layer = embed_layer
        if len(window_shape) == 2:
            ndim = 2
            win_x, win_y = window_shape
            win_z = 0
        elif window_shape[-1] == 1:
            ndim = 2
            win_x, win_y = window_shape[:2]
            win_z = 0
        else:
            win_x, win_y, win_z = window_shape
            ndim = 3

        z, y, x = coors[:, 0] - win_z / 2, coors[:, 1] - win_y / 2, coors[:, 2] - win_x / 2

        if normalize_pos:
            x = x / win_x * 2 * 3.1415  # [-pi, pi]
            y = y / win_y * 2 * 3.1415  # [-pi, pi]
            z = z / win_z * 2 * 3.1415  # [-pi, pi]

        if ndim == 2:
            location = torch.stack((x, y), dim=-1)
        else:
            location = torch.stack((x, y, z), dim=-1)
        pos_embed = embed_layer(location)

        return pos_embed

    def get_patch_and_mask(self, x_indices):

        batch_size = int(x_indices[:, 0].max().item() + 1)

        unique_win, idx_map, cnt_per_patch = torch.unique(
            x_indices[:, 0], sorted=True, return_inverse=True, return_counts=True
        )

        patch_size = cnt_per_patch.max().item()

        voxel_idx = torch.arange(len(x_indices[:, 0]), device=x_indices.device)
        win_indices = torch.zeros(batch_size, patch_size, dtype=torch.int32, device=x_indices.device)
        win_mask = torch.zeros(batch_size, patch_size, dtype=torch.int32, device=x_indices.device)

        row = idx_map
        col = torch.zeros_like(row)
        for i in range(int(batch_size)):
            col[idx_map == i] = torch.arange(cnt_per_patch[i], device=col.device)

        win_indices[row, col] = voxel_idx.int()
        win_mask[row, col] = 1

        return win_indices, win_mask


@torch.inference_mode()
def get_patch_idx(indices, o_p):
    # indices = x_patch.indices.clone()
    batch_size = indices[:, 0].max().item() + 1
    patch_batch_indices = indices[:, 0].clone()
    for i in range(int(batch_size)):
        mask = indices[:, 0] == i
        b = mask.sum()

        p = o_p[i + 1]
        p_b = o_p[i + 1] - o_p[i]

        p_share = b // p_b
        p_unq = b % p_b

        p_list = torch.full((p_b + 1,), p_share)
        p_list[1:p_unq + 1] += 1
        p_list[0] = 0

        p_list = p_list.cumsum(dim=0)

        patch_batch_indices_b = patch_batch_indices[mask]
        p_pre = o_p[i]
        for m in range(p_b):
            patch_batch_indices_b[p_list[m]:p_list[m + 1]] = p_pre + m

        patch_batch_indices[mask] = patch_batch_indices_b
    return patch_batch_indices


@torch.inference_mode()
def get_batch_idx(indices, o_p, batch_id):
    # indices = x_patch.indices.clone()
    patch_size = o_p[-1]
    patch_batch_indices = indices[:, 0].clone()
    batch_size = len(o_p) - 1
    for i in range(patch_size):
        mask = indices[:, 0] == i
        # b = mask.sum()
        patch_batch_indices[mask] = batch_id[i].float()
    return patch_batch_indices


class CSBA_Net(nn.Module):
    def __init__(self, dim, down_scale_list, group_size, layers, window_shape, l_min_P=[0.1, 0.1, 0.1, 0.1]):
        super().__init__()

        self.dim = dim
        self.down_scale_list = down_scale_list
        self.group_size = group_size
        self.layers = layers
        self.window_shape = window_shape
        self.window_partition = FlatWinMap(self.window_shape, self.group_size, shift=False)
        self.CSBA_U_block_x = CSBA_U_block(dim, down_scale_list, layers)
        self.CSBA_U_block_y = CSBA_U_block(dim, down_scale_list, layers)
        self.l_min_P = l_min_P

    def forward(self, x):
        batch_size_raw = x.batch_size

        order_x, order_y, _, o_p = self.window_partition(x)

        # batch2patch_indices = get_patch_idx(x.indices, o_p)

        batch_id = torch.zeros(o_p[-1], dtype=torch.int32, device=x.indices.device)
        for i in range(batch_size_raw):
            p_pre = o_p[i]
            p_post = o_p[i + 1]
            batch_id[p_pre:p_post] = i

        ###### X方向分patch ######
        # featuresraw = x.features.clone()
        # indicesraw = x.indices.clone()

        features = x.features.clone()
        features = features[order_x]
        x = x.replace_feature(features.contiguous())

        indices = x.indices.clone()
        indices = indices[order_x]
        x.indices = indices.contiguous()
        # x.indices[:, 0] = batch2patch_indices
        # x.batch_size = o_p[-1]

        x_patche = self.CSBA_U_block_x(x, batch_id, o_p, l_min_P=self.l_min_P)
        # x_patche = x_patches[0]
        ######### 整合，恢复batch #########
        # x_indices = x_patche.indices.clone()
        # patch2batch_indices = get_batch_idx(x_indices, o_p, batch_id)
        # x.indices[:, 0] = patch2batch_indices
        # x.batch_size = len(o_p)-1

        x = x.replace_feature(x_patche.features.contiguous())

        # shunxu
        indices = x.indices.clone()
        indices[order_x] = indices.clone()
        x.indices = indices.contiguous()
        x.batch_size = batch_size_raw

        features = x.features.clone()
        features[order_x] = features.clone()
        x = x.replace_feature(features.contiguous())

        ###### Y方向分patch ######
        features = x.features.clone()
        features = features[order_y]
        x = x.replace_feature(features.contiguous())

        indices = x.indices.clone()
        indices = indices[order_y]
        x.indices = indices.contiguous()
        # x.indices[:, 0] = batch2patch_indices
        # x.batch_size = o_p[-1]

        x_patche = self.CSBA_U_block_y(x, batch_id, o_p, l_min_P=self.l_min_P)
        # x_patche = x_patches[0]
        ######### 整合，恢复batch #########
        # x_indices = x_patche.indices.clone()
        # patch2batch_indices = get_batch_idx(x_indices, o_p, batch_id)
        # x.indices[:, 0] = patch2batch_indices
        # x.batch_size = len(o_p)-1

        x = x.replace_feature(x_patche.features.contiguous())

        indices = x.indices.clone()
        indices[order_y] = indices.clone()
        x.indices = indices.contiguous()
        x.batch_size = batch_size_raw

        features = x.features.clone()
        features[order_y] = features.clone()
        x = x.replace_feature(features.contiguous())

        return x

    def get_patch(self, x, mappings, direction, group_size):

        sparse_shape = x.spatial_shape
        indices = mappings[direction]

        x_feat = x.features.clone()
        x_feat = x_feat[indices][mappings["flat2win"]]
        # x_feat_patch = x_feat.view(-1, self.group_size, x.features.shape[-1])
        x_idx = x.indices.clone()
        x_idx = x_idx[indices][mappings["flat2win"]]
        x_idx_patch = x_idx.view(-1, group_size, x.indices.shape[-1])

        x_idx_raw = x.indices.clone()
        x_idx_raw = x_idx_raw[indices][mappings["flat2win"]]
        x_idx_raw_patch = x_idx_raw.view(-1, group_size, x.indices.shape[-1])
        batch_id = torch.zeros(x_idx_patch.shape[0], dtype=torch.int32, device=x.indices.device)

        for i in range(x_idx_patch.shape[0]):
            x_idx_patch[i, :, 0] = i
            batch_id[i] = x_idx_raw_patch[i, 0, 0]
        x_idx = x_idx.view(-1, x.indices.shape[-1])
        batch_size_patch = x_idx_patch.shape[0]
        x_patch = spconv.SparseConvTensor(
            features=x_feat,
            indices=x_idx.int(),
            spatial_shape=sparse_shape,
            batch_size=batch_size_patch
        )

        return x_patch, indices, batch_id


# for waymo and nuscenes, kitti, once
class CSBA_1layer_Backbone(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()

        self.model_cfg = model_cfg

        self.sparse_shape = grid_size[::-1]  # + [1, 0, 0]
        norm_fn = partial(nn.LayerNorm)

        self.dim = dim = model_cfg.FEATURE_DIM

        self.window_size = model_cfg.WINDOW_SIZE
        self.down_scale_list = model_cfg.DOWN_SCALE
        self.group_size = model_cfg.GROUP_SIZE
        self.layers = model_cfg.CBSA_LAYERS

        self.window_shape = model_cfg.WINDOW_SHAPE

        down_scale_list = self.down_scale_list  # [x,y,z]

        self.CSBA_Net_1 = CSBA_Net(dim, down_scale_list, self.group_size, self.layers, self.window_shape,
                                   l_min_P=[0.1, 0.1, 0.1, 0.1])
        self.down_1 = PatchMerging3D(self.dim, self.dim, down_scale=[2, 2, 2], norm_layer=norm_fn, diffusion=False,
                                     diff_scale=0.2)

        self.CSBA_Net_2 = CSBA_Net(dim, down_scale_list, self.group_size, self.layers, self.window_shape,
                                   l_min_P=[0.1, 0.1, 0.1, 0.1])
        self.down_2 = PatchMerging3D(self.dim, self.dim, down_scale=[2, 2, 2], norm_layer=norm_fn, diffusion=False,
                                     diff_scale=0.2)

        self.CSBA_Net_3 = CSBA_Net(dim, down_scale_list, self.group_size, self.layers, self.window_shape,
                                   l_min_P=[0.1, 0.1, 0.1, 0.1])

        self.num_point_features = dim

    def forward(self, batch_dict):
        voxel_features = batch_dict['voxel_features']
        voxel_coords = batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']

        x = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )

        device = x.features.device

        x1 = self.CSBA_Net_1(x)
        x2, _ = self.down_1(x1)

        x2 = self.CSBA_Net_2(x2)
        x3, _ = self.down_2(x2)

        x3 = self.CSBA_Net_3(x3)

        multi_scale_3d_features = {
            'x_conv1': x1,
            'x_conv2': x2,
            'x_conv3': x3,

        }
        batch_dict.update({
            'multi_scale_3d_features': multi_scale_3d_features
        })

        batch_dict.update({
            'encoded_spconv_tensor': x1,
            'encoded_spconv_tensor_stride': 3
        })

        multi_scale_spatial_shape = {
            'spatial_shape1': x1.spatial_shape,
            'spatial_shape2': x2.spatial_shape,
            'spatial_shape3': x3.spatial_shape,
        }
        batch_dict.update({
            'multi_scale_spatial_shape': multi_scale_spatial_shape
        })

        return batch_dict


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return torch.nn.functional.relu
    if activation == "gelu":
        return torch.nn.functional.gelu

    if activation == "glu":
        return torch.nn.functional.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")


class PatchMerging3D(nn.Module):
    def __init__(self, dim, out_dim=-1, down_scale=[2, 2, 2], norm_layer=nn.LayerNorm, diffusion=False, diff_scale=0.2):
        super().__init__()
        self.dim = dim

        self.sub_conv = spconv.SparseSequential(
            spconv.SubMConv3d(dim, dim, 3, bias=False, indice_key='subm'),
            nn.LayerNorm(dim),
            nn.GELU(),
        )

        if out_dim == -1:
            self.norm = norm_layer(dim)
        else:
            self.norm = norm_layer(out_dim)

        self.sigmoid = nn.Sigmoid()
        self.down_scale = down_scale
        self.diffusion = diffusion
        self.diff_scale = diff_scale

        self.num_points = 6  # 3

    def forward(self, x, coords_shift=1, diffusion_scale=4, min_P=0.1):
        assert diffusion_scale == 4 or diffusion_scale == 2
        x = self.sub_conv(x)

        d, h, w = x.spatial_shape
        down_scale = self.down_scale

        if self.diffusion:
            x_feat_att = x.features.mean(-1)
            batch_size = x.indices[:, 0].max() + 1
            selected_diffusion_feats_list = [x.features.clone()]
            selected_diffusion_coords_list = [x.indices.clone()]
            for i in range(batch_size):
                mask = x.indices[:, 0] == i
                valid_num = mask.sum()
                K = int(valid_num * self.diff_scale)
                _, indices = torch.topk(x_feat_att[mask], K)

                selected_coords_copy = x.indices[mask][indices].clone()
                selected_coords_num = selected_coords_copy.shape[0]
                selected_coords_expand = selected_coords_copy.repeat(diffusion_scale, 1)
                selected_feats_expand = x.features[mask][indices].repeat(diffusion_scale, 1) * 0.0

                selected_coords_expand[selected_coords_num * 0:selected_coords_num * 1, 3:4] = (
                        selected_coords_copy[:, 3:4] - coords_shift).clamp(min=0, max=w - 1)
                selected_coords_expand[selected_coords_num * 0:selected_coords_num * 1, 2:3] = (
                        selected_coords_copy[:, 2:3] + coords_shift).clamp(min=0, max=h - 1)
                selected_coords_expand[selected_coords_num * 0:selected_coords_num * 1, 1:2] = (
                    selected_coords_copy[:, 1:2]).clamp(min=0, max=d - 1)

                selected_coords_expand[selected_coords_num:selected_coords_num * 2, 3:4] = (
                        selected_coords_copy[:, 3:4] + coords_shift).clamp(min=0, max=w - 1)
                selected_coords_expand[selected_coords_num:selected_coords_num * 2, 2:3] = (
                        selected_coords_copy[:, 2:3] + coords_shift).clamp(min=0, max=h - 1)
                selected_coords_expand[selected_coords_num:selected_coords_num * 2, 1:2] = (
                    selected_coords_copy[:, 1:2]).clamp(min=0, max=d - 1)

                if diffusion_scale == 4:
                    #                         print('####diffusion_scale==4')
                    selected_coords_expand[selected_coords_num * 2:selected_coords_num * 3, 3:4] = (
                            selected_coords_copy[:, 3:4] - coords_shift).clamp(min=0, max=w - 1)
                    selected_coords_expand[selected_coords_num * 2:selected_coords_num * 3, 2:3] = (
                            selected_coords_copy[:, 2:3] - coords_shift).clamp(min=0, max=h - 1)
                    selected_coords_expand[selected_coords_num * 2:selected_coords_num * 3, 1:2] = (
                        selected_coords_copy[:, 1:2]).clamp(min=0, max=d - 1)

                    selected_coords_expand[selected_coords_num * 3:selected_coords_num * 4, 3:4] = (
                            selected_coords_copy[:, 3:4] + coords_shift).clamp(min=0, max=w - 1)
                    selected_coords_expand[selected_coords_num * 3:selected_coords_num * 4, 2:3] = (
                            selected_coords_copy[:, 2:3] - coords_shift).clamp(min=0, max=h - 1)
                    selected_coords_expand[selected_coords_num * 3:selected_coords_num * 4, 1:2] = (
                        selected_coords_copy[:, 1:2]).clamp(min=0, max=d - 1)

                selected_diffusion_coords_list.append(selected_coords_expand)
                selected_diffusion_feats_list.append(selected_feats_expand)

            coords = torch.cat(selected_diffusion_coords_list)
            final_diffusion_feats = torch.cat(selected_diffusion_feats_list)

        else:
            # coords = x.indices.clone()
            # final_diffusion_feats = x.features.clone()

            selected_diffusion_coords_list = []
            selected_diffusion_feats_list = []

            batch_size = x.indices[:, 0].max() + 1

            x_feat = x.features.clone()
            x_coords = x.indices.clone()
            x_feat_att = x.features.clone().mean(-1)
            # x_feat_att = x_feat_att - x_feat_att.min()

            for i in range(batch_size):
                mask = x.indices[:, 0] == i
                features_copy = x_feat[mask]
                coords_copy = x_coords[mask]
                features_att = x_feat_att[mask]
                features_att = features_att - features_att.min()
                # features_att = features_att.abs()
                P_max = features_att.max()
                pthreshold = P_max * min_P

                indices = features_att >= pthreshold
                selected_diffusion_feats_list.append(features_copy[indices])
                selected_diffusion_coords_list.append(coords_copy[indices])
            coords = torch.cat(selected_diffusion_coords_list)
            final_diffusion_feats = torch.cat(selected_diffusion_feats_list)

        coords[:, 3:4] = coords[:, 3:4] // down_scale[0]
        coords[:, 2:3] = coords[:, 2:3] // down_scale[1]
        coords[:, 1:2] = coords[:, 1:2] // down_scale[2]

        scale_xyz = (x.spatial_shape[0] // down_scale[2]) * (x.spatial_shape[1] // down_scale[1]) * (
                x.spatial_shape[2] // down_scale[0])
        scale_yz = (x.spatial_shape[0] // down_scale[2]) * (x.spatial_shape[1] // down_scale[1])
        scale_z = (x.spatial_shape[0] // down_scale[2])

        merge_coords = coords[:, 0].int() * scale_xyz + coords[:, 3] * scale_yz + coords[:, 2] * scale_z + coords[:, 1]

        features_expand = final_diffusion_feats

        new_sparse_shape = [math.ceil(x.spatial_shape[i] / down_scale[2 - i]) for i in range(3)]
        unq_coords, unq_inv = torch.unique(merge_coords, return_inverse=True, return_counts=False, dim=0)

        x_merge = torch_scatter.scatter_add(features_expand, unq_inv, dim=0)

        unq_coords = unq_coords.int()
        voxel_coords = torch.stack((unq_coords // scale_xyz,
                                    (unq_coords % scale_xyz) // scale_yz,
                                    (unq_coords % scale_yz) // scale_z,
                                    unq_coords % scale_z), dim=1)
        voxel_coords = voxel_coords[:, [0, 3, 2, 1]]

        x_merge = self.norm(x_merge)

        x_merge = spconv.SparseConvTensor(
            features=x_merge,
            indices=voxel_coords.int(),
            spatial_shape=new_sparse_shape,
            batch_size=x.batch_size
        )
        return x_merge, unq_inv

