from functools import partial
import math
import numpy as np
import torch.nn as nn
import torch_scatter
from torch.nn import functional as F
from ...utils.spconv_utils import replace_feature, spconv
from einops import rearrange, repeat
import torch.nn.init as init
import torch
from .hilbert import encode as hilbert_encode_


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
    def __init__(self, dim, out_dim=-1, down_scale=(2, 2, 2),
                 norm_layer=nn.LayerNorm, diffusion=False, diff_scale=0.2):
        super().__init__()
        self.dim = dim
        if len(down_scale) != 3 or any(not math.isfinite(float(s)) or float(s) <= 0
                                       for s in down_scale):
            raise ValueError("down_scale must contain three finite positive XYZ extents")
        self.down_scale = tuple(float(s) for s in down_scale)
        self.eps = 1e-6

    def forward(self, spatial_shape, x_feat, x_coords, min_P=0.1):
        if x_feat.ndim != 2 or x_feat.shape[1] != self.dim:
            raise ValueError("x_feat must have shape [N, dim]")
        if x_coords.shape != (x_feat.shape[0], 4):
            raise ValueError("x_coords must have shape [N, 4] in batch, Z, Y, X order")
        if not x_feat.is_floating_point():
            raise TypeError("x_feat must be floating point")
        if x_feat.device != x_coords.device:
            raise ValueError("features and coordinates must be on the same device")

        # FP32 accumulation for half inputs; retain FP64 for precision checks.
        feature_dtype = torch.float64 if x_feat.dtype == torch.float64 else torch.float32
        coordinate_dtype = torch.float64 if x_coords.dtype == torch.float64 else torch.float32
        features = x_feat.to(feature_dtype)
        coordinates = x_coords[:, 1:].to(coordinate_dtype)
        if not x_feat.shape[0]:
            return x_feat.clone(), x_coords.to(coordinate_dtype).clone()

        scale_zyx = coordinates.new_tensor(self.down_scale[::-1])
        window_zyx = torch.floor(coordinates / scale_zyx).long()
        keys = torch.cat((x_coords[:, :1].long(), window_zyx), dim=1)
        unique_keys, inverse, counts = torch.unique(
            keys, dim=0, return_inverse=True, return_counts=True)
        num_windows = unique_keys.shape[0]

        response = features.mean(dim=-1)
        response_sum = features.new_zeros(num_windows).index_add(0, inverse, response)
        valid = response_sum.abs() > self.eps
        denominator = torch.where(valid, response_sum, torch.ones_like(response_sum))
        weights = response / denominator[inverse]
        weights = torch.where(valid[inverse], weights,
                              counts[inverse].to(feature_dtype).reciprocal())

        # features[:,:] = 1

        merged_features = features.new_zeros((num_windows, self.dim)).index_add(
            0, inverse, features * weights[:, None])
        centers = coordinates.new_zeros((num_windows, 3)).index_add(
            0, inverse, coordinates * weights.to(coordinate_dtype)[:, None])
        merged_coords = torch.cat((unique_keys[:, :1].to(coordinate_dtype), centers), dim=1)

        # Keep input spatial ordering, independent of feature response magnitude.
        first = torch.full((num_windows,), len(x_feat), device=x_feat.device, dtype=torch.long)
        first.scatter_reduce_(0, inverse, torch.arange(len(x_feat), device=x_feat.device),
                              reduce="amin", include_self=True)
        order = first.argsort()
        return (merged_features[order].to(x_feat.dtype).contiguous(),
                merged_coords[order].contiguous())


class AdaptiveWeightWinMerging3D(WeightWinMerging3D):
    def __init__(self, dim, out_dim=-1, down_scale=(2, 2, 2),
                 norm_layer=nn.LayerNorm, diffusion=False, diff_scale=0.2,
                 *, split_ratio=0.1, k=2):
        super().__init__(dim, out_dim, down_scale, norm_layer, diffusion, diff_scale)
        if not math.isfinite(float(split_ratio)) or not 0 <= split_ratio <= 1:
            raise ValueError("split_ratio must be in [0, 1]")
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer")
        self.split_ratio = float(split_ratio)
        self.k = int(k)

    def forward(self, spatial_shape, x_feat, x_coords, min_P=0.1, *, group_ids=None):
        if group_ids is not None:
            if not isinstance(group_ids, torch.Tensor):
                raise TypeError("group_ids must be an integer tensor")
            if group_ids.shape != (x_feat.shape[0],):
                raise ValueError("group_ids must have shape [N]")
            if group_ids.device != x_feat.device:
                raise ValueError("group_ids and features must be on the same device")
            if group_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                raise TypeError("group_ids must be an integer tensor")
        if self.split_ratio == 0 or self.k == 1 or x_feat.shape[0] == 0:
            return super().forward(spatial_shape, x_feat, x_coords, min_P)
        if x_feat.ndim != 2 or x_feat.shape[1] != self.dim:
            raise ValueError("x_feat must have shape [N, dim]")
        if x_coords.shape != (x_feat.shape[0], 4):
            raise ValueError("x_coords must have shape [N, 4] in batch, Z, Y, X order")
        if not x_feat.is_floating_point():
            raise TypeError("x_feat must be floating point")
        if x_feat.device != x_coords.device:
            raise ValueError("features and coordinates must be on the same device")

        feature_dtype = torch.float64 if x_feat.dtype == torch.float64 else torch.float32
        coordinate_dtype = torch.float64 if x_coords.dtype == torch.float64 else torch.float32
        features = x_feat.to(feature_dtype)
        coordinates = x_coords[:, 1:].to(coordinate_dtype)
        scale_zyx = coordinates.new_tensor(self.down_scale[::-1])
        window_zyx = torch.floor(coordinates / scale_zyx).long()
        scene_ids = x_coords[:, :1].long()
        local_group_ids = torch.zeros_like(scene_ids) if group_ids is None else group_ids.long()[:, None]
        # Keep scene identity separate: local group IDs can repeat across scenes.
        base_keys = torch.cat((scene_ids, local_group_ids, window_zyx), dim=1)
        windows, base_inverse, base_counts = torch.unique(
            base_keys, dim=0, return_inverse=True, return_counts=True)
        response = features.mean(dim=-1)

        # Ranking and partition selection are discrete; weighted aggregation
        # below still differentiates through the original response values.
        with torch.no_grad():
            scores = response.new_zeros(len(windows)).index_add_(0, base_inverse, response)
            scores = scores / base_counts.to(feature_dtype)
            _, window_group, windows_per_group = torch.unique(
                windows[:, :2], dim=0, return_inverse=True, return_counts=True)
            # Stable sorts give descending response within each group, retaining
            # lexicographic window order for ties, without a Python loop per group.
            ranking = torch.argsort(scores, descending=True, stable=True)
            ranking = ranking[torch.argsort(window_group[ranking], stable=True)]
            ranked_groups = window_group[ranking]
            starts = windows_per_group.cumsum(0) - windows_per_group
            rank_in_group = torch.arange(len(windows), device=x_feat.device) - starts[ranked_groups]
            quota = torch.ceil(windows_per_group.to(torch.float64) * self.split_ratio).long()
            selected = torch.zeros(len(windows), device=x_feat.device, dtype=torch.bool)
            selected[ranking] = rank_in_group < quota[ranked_groups]

            # Local subdivision prevents crossing base-window boundaries for
            # noninteger/anisotropic extents. Preserve base ID in the merge key.
            local = coordinates - window_zyx.to(coordinate_dtype) * scale_zyx
            subcell = torch.floor(local / (scale_zyx / self.k)).long()
            subcell = subcell.clamp(0, self.k - 1)
            subcell = torch.where(selected[base_inverse, None], subcell, torch.zeros_like(subcell))
            keys = torch.cat((base_inverse[:, None], subcell), dim=1)
            groups, inverse, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)

        response_sum = response.new_zeros(len(groups)).index_add(0, inverse, response)
        valid = response_sum.abs() > self.eps
        denominator = torch.where(valid, response_sum, torch.ones_like(response_sum))

        weights = torch.where(valid[inverse], response / denominator[inverse],
                              counts[inverse].to(feature_dtype).reciprocal())
        merged_features = features.new_zeros((len(groups), self.dim)).index_add(
            0, inverse, features * weights[:, None])
        centers = coordinates.new_zeros((len(groups), 3)).index_add(
            0, inverse, coordinates * weights.to(coordinate_dtype)[:, None])
        scene_ids = windows[groups[:, 0], :1].to(coordinate_dtype)
        merged_coords = torch.cat((scene_ids, centers), dim=1)

        first = torch.full((len(groups),), len(x_feat), device=x_feat.device, dtype=torch.long)
        first.scatter_reduce_(0, inverse, torch.arange(len(x_feat), device=x_feat.device),
                              reduce="amin", include_self=True)
        order = first.argsort()
        return (merged_features[order].to(x_feat.dtype).contiguous(),
                merged_coords[order].contiguous())


class FFN(nn.Module):
    def __init__(self, dim, hidden_dim=None, dropout=0.1):
        super().__init__()
        hidden_dim = 4 * dim if hidden_dim is None else hidden_dim
        self.linear1 = nn.Linear(dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(hidden_dim, dim)
        self.dim = dim
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)


        self.dropout1 = nn.Identity()
        self.dropout2 = nn.Identity()

        self.activation = _get_activation_fn('relu')


    def forward(self, skip_features, x):
        src2 = x
        src = skip_features + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class attention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        if dim != heads * dim_head:
            raise ValueError("dim must equal heads * dim_head")
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        # self.out_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Identity()
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Identity()

    def _project(self, features, linear):
        # Project across all channels, then restore [batch, heads, tokens, dim_head].
        features = features.transpose(1, 2).flatten(2)
        return linear(features).unflatten(-1, (self.heads, self.dim_head)).transpose(1, 2)

    def forward(self, query, key, value, mask_Q=None, mask_KV=None):
        query = self._project(query, self.q_proj)
        key = self._project(key, self.k_proj)
        value = self._project(value, self.v_proj)
        dots = (query @ key.transpose(-1, -2)) * self.scale
        # Mask query/key pairs, not just logits: a fully masked row would
        # otherwise become uniform after softmax and leak into A^T broadcasting.
        valid_pairs = torch.ones_like(dots, dtype=torch.bool)
        if mask_Q is not None:
            valid_pairs = valid_pairs & mask_Q[:, None, :, None].bool()
        if mask_KV is not None:
            valid_pairs = valid_pairs & mask_KV[:, None, None, :].bool()
        dots = dots.masked_fill(~valid_pairs, torch.finfo(dots.dtype).min)
        attn = self.attend(dots).masked_fill(~valid_pairs, 0.0)
        attn = self.dropout(attn)
        out = self._project(attn @ value, self.out_proj)
        # Clear the output bias for invalid queries and groups with no valid keys.
        out = out.masked_fill(~valid_pairs.any(dim=-1, keepdim=True), 0.0)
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
            SparseBasicBlock(dim, dim, norm_fn=norm_fn),
            SparseBasicBlock(dim, dim, norm_fn=norm_fn),
            # nn.Identity()
        )
        self.sub_conv_out = spconv.SparseSequential(
            SparseBasicBlock(dim, dim, norm_fn=norm_fn),
            SparseBasicBlock(dim, dim, norm_fn=norm_fn),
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
        PRE_FFN_block_list = []
        Down_block_list = []
        Down_block_list2 = []
        self.pos_emb_list_cross_pre = nn.ModuleList()
        self.pos_emb_list_cross_post = nn.ModuleList()

        self.respos_emb_list_cross_pre = nn.ModuleList()
        self.respos_emb_list_cross_post = nn.ModuleList()
        self.softmax_att = nn.ModuleList()


        self.pos_emb_list_self = nn.ModuleList()

        diffusion_l = [False, False, False, False]

        self.layers = layers
        self.dim = dim

        for i in range(layers):
            # Down_block_list.append(WeightWinMerging3D(dim, dim, down_scale=down_scale_list[i],
            #                                           norm_layer=norm_fn_spconv, diffusion=diffusion_l[i], diff_scale=False))
            Down_block_list.append(AdaptiveWeightWinMerging3D(dim, dim, down_scale=down_scale_list[i],
                                                      norm_layer=norm_fn_spconv, diffusion=diffusion_l[i], k=2+2*i))
            # Down_block_list.append(PatchMerging3D(self.dim, self.dim, down_scale=[2, 2, 2], norm_layer=norm_fn,
            #                                       diffusion=False, diff_scale=0.2))

            self.pos_emb_list_cross_pre.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))
            self.pos_emb_list_cross_post.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))
            # self.pos_emb_list_self.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))

            # self.respos_emb_list_cross_pre.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))
            # self.respos_emb_list_cross_post.append(PositionEmbeddingLearned(input_channel=3, num_pos_feats=dim))

            proj_block_pre_list.append(spconv.SparseSequential(
                # SparseBasicBlock(dim, dim, norm_fn=norm_fn_spconv),
                # SparseBasicBlock(dim, dim, norm_fn=norm_fn_spconv),
                nn.Identity()
            ))
            proj_block_post_list.append(spconv.SparseSequential(
                # SparseBasicBlock(dim, dim, norm_fn=norm_fn_spconv),
                # SparseBasicBlock(dim, dim, norm_fn=norm_fn_spconv),
                nn.Identity()
            ))

            Down_att_block_list.append(attention(dim, 8, dim // 8))
            UP_att_block_list.append(attention(dim, 8, dim // 8))

            # Down_att_block_list.append(nn.MultiheadAttention(dim, 8, dropout=0.1, batch_first=True))
            # UP_att_block_list.append(nn.MultiheadAttention(dim, 8, dropout=0.1, batch_first=True))



            # FFN_block_list.append(ISTA(dim, dim))
            FFN_block_list.append(FFN(dim, hidden_dim=4 * dim, dropout=0))

            PRE_FFN_block_list.append(FFN(dim, hidden_dim=4 * dim, dropout=0))


            self.softmax_att.append(nn.Softmax(dim=-1))



        self.proj_pre_blocks = nn.ModuleList(proj_block_pre_list)
        self.proj_post_blocks = nn.ModuleList(proj_block_post_list)

        # self.proj_pre_blocks = proj_block_pre_list
        # self.proj_post_blocks = proj_block_post_list

        self.Down_att_blocks = nn.ModuleList(Down_att_block_list)
        self.UP_att_blocks = nn.ModuleList(UP_att_block_list)
        self.FFN_blocks = nn.ModuleList(FFN_block_list)
        self.PRE_FFN_blocks = nn.ModuleList(PRE_FFN_block_list)
        self.Down_blocks = nn.ModuleList(Down_block_list)

        self.heads = 8
        self.dim_head = dim // self.heads

    def forward(self, x, weight_coords_res, batch_id, o_p, l_min_P=[0.1, 0.1, 0.1, 0.1], ifshow = False):

        x = self.sub_conv(x)
        batch_size = x.batch_size
        self.batch_size = batch_size

        x_src = x.features
        x_croods = x.indices.float()
        x_croods[:,1:] = x_croods[:,1:] + weight_coords_res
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

        # if ifshow:
        #     from .show_points import show_voxel, show_voxel_win
        #     features_att = x_src.clone().mean(-1)
        #     features_att = features_att - features_att.min()
        #     show_voxel(x_croods[:, [2, 3, 1]].detach().float().cpu(), features_att)  #

        attn_Broadcast_l = []

        for i in range(self.layers):
            # x_pre = x_l[-1]

            x_src_pre = x_src_l[-1]
            x_croods_pre = x_croods_l[-1]

            win_indices_pre, win_mask_pre = patch_index_l[-1], patch_mask_l[-1]
            patch2batch_indices_pre = patch2batch_l[-1]
            batch2patch_indices_pre = batch2patch_l[-1]

            x_croods_pre[:, 0] = patch2batch_indices_pre

            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att1 = x_src_pre.clone().mean(-1)
            #     features_att1 = features_att1 - features_att1.min()+1
            #     features_att1 = torch.log(features_att1)
            #     features_att1 = features_att1 - features_att1.min()
            #     show_voxel(x_croods_pre[:, [2, 3, 1]].detach().float().cpu(), features_att1)  #

            divisor_pre = torch.tensor(self.down_scale_list[i], dtype=x_croods_pre.dtype, device=x_croods_pre.device)
            spatial_shape_pre = [math.ceil(x / y) for x, y in zip(x_spatial_shape, self.down_scale_list[i])]
            x_src_pre = self._SPproject(x_src_pre, x_croods_pre, spatial_shape_pre, self.proj_pre_blocks[i], divisor_pre)


            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att2 = x_src_pre.clone().mean(-1)
            #     features_att2 = features_att2 - features_att2.min()+1
            #     features_att2 = torch.log(features_att2)
            #     show_voxel(x_croods_pre[:, [2, 3, 1]].detach().float().cpu(), features_att2)  #

            # Rank subdivision candidates within the current attention groups.
            # Coordinates retain scene IDs for the sparse convolutions below.
            x_src_post, x_croods_post = self.Down_blocks[i](
                x.spatial_shape, x_src_pre, x_croods_pre, min_P=l_min_P[i],
                group_ids=batch2patch_indices_pre.long())

            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att = x_src_post.clone().mean(-1)
            #     features_att = features_att - features_att.min()+1
            #     features_att = torch.log(features_att)
            #     show_voxel(x_croods_post[:, [2, 3, 1]].detach().float().cpu(), features_att)  #

            pos_emb_pre = self.get_pos_embed(spatial_shape=x_spatial_shape, coors=x_croods_pre[:, 1:],
                                             embed_layer=self.pos_emb_list_cross_pre[i])
            key_features = x_src_pre + pos_emb_pre


            # divisor_post = torch.tensor(self.down_scale_list[i+1], dtype=x_croods_post.dtype, device=x_croods_post.device)
            # spatial_shape_post = [math.ceil(x / y) for x, y in zip(x_spatial_shape, self.down_scale_list[i+1])]
            # x_src_post = self._SPproject(x_src_post, x_croods_post, spatial_shape_post, self.proj_post_blocks[i], divisor_post)


            pos_emb_post = self.get_pos_embed(spatial_shape=x_spatial_shape, coors=x_croods_post[:, 1:],
                                              embed_layer=self.pos_emb_list_cross_post[i])
            # Position informs correspondence (Q/K), never the value payload
            # or the coarse residual passed into the next hierarchy level.
            query_features = x_src_post + pos_emb_post

            value_patch = x_src_pre[win_indices_pre.long()]
            key_patch = key_features[win_indices_pre.long()]
            b, n_pre, c = value_patch.shape
            K = key_patch.reshape(b, n_pre, self.heads, self.dim_head).permute(0, 2, 1, 3)
            V = value_patch.reshape(b, n_pre, self.heads, self.dim_head).permute(0, 2, 1, 3)

            # batch2patch_indices
            batch2patch_indices_post = get_patch_idx(x_croods_post, o_p)
            batch2patch_l.append(batch2patch_indices_post)
            x_croods_post[:, 0] = batch2patch_indices_post
            # patch2batch_indices
            patch2batch_indices_post = get_batch_idx(x_croods_post, o_p, batch_id)
            patch2batch_l.append(patch2batch_indices_post)

            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att = x_src_post.clone().mean(-1)
            #     features_att = features_att - features_att.min()
            #     show_voxel(x_croods_post[:, [2, 3, 1]].detach().float().cpu(), features_att)  #

            win_indices_post, win_mask_post = self.get_patch_and_mask(x_croods_post)

            x_post_feat = x_src_post.clone()
            # x_post_feat = self.proj_blocks[i](x_post_feat)

            x_post_feat_patch = query_features[win_indices_post.long()]
            _, n_post, _ = x_post_feat_patch.shape
            Q = x_post_feat_patch.reshape(b, n_post, self.heads, self.dim_head).permute(0, 2, 1, 3)  # [b, h, n1, c/h]
            src_Extraction, attn_Broadcast = self.Down_att_blocks[i](Q, K, V, win_mask_post, win_mask_pre)
            src_Extraction = rearrange(src_Extraction, 'b h n k -> b n (h k)')  # [b, n1, c]

            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     croods = x_croods_post[win_indices_post.long()]
            #     features_att = src_Extraction.clone().mean(-1).mean(-2)
            #     features_att = features_att - features_att.min()
            #     show_voxel(croods[5, :, [2, 3, 1]].detach().float().cpu(), features_att[5, :])  #

            # src_Extraction = self.PRE_FFN_blocks[i](src_Extraction, x_post_feat[win_indices_post.long()])
            src_Extraction = self.PRE_FFN_blocks[i](x_post_feat[win_indices_post.long()], src_Extraction)

            patch_mask_post_plane = win_mask_post.reshape(-1)
            patch_index_post_plane_real = win_indices_post.reshape(-1)[[patch_mask_post_plane == 1]]
            src_Extraction = src_Extraction.reshape(-1, c)[[patch_mask_post_plane == 1]]

            # x_src_post[patch_index_post_plane_real.long()] = x_src_post[patch_index_post_plane_real.long()] + src_Extraction
            x_src_post[patch_index_post_plane_real.long()] = src_Extraction

            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att = x_src_post.clone().mean(-1)
            #     features_att = features_att - features_att.min()
            #     show_voxel(x_croods_post[:, [2, 3, 1]].detach().float().cpu(), features_att)  #
            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att = x_post_feat.clone().mean(-1)
            #     features_att = features_att - features_att.min()
            #     show_voxel(x_croods_post[:, [2, 3, 1]].detach().float().cpu(), features_att)  #

            # x_src_post = self.PRE_FFN_blocks[i](x_src_post, x_post_feat)

            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att = x_src_post.clone().mean(-1)
            #     features_att = features_att - features_att.min()
            #     show_voxel(x_croods_post[:, [2, 3, 1]].detach().float().cpu(), features_att)  #

            # x_src_post = x_src_post + x_post_feat

            attn_Broadcast_l.append(attn_Broadcast)

            divisor_post = torch.tensor(self.down_scale_list[i+1], dtype=x_croods_post.dtype, device=x_croods_post.device)
            spatial_shape_post = [math.ceil(x / y) for x, y in zip(x_spatial_shape, self.down_scale_list[i+1])]
            x_croods_post[:, 0] = patch2batch_indices_post
            x_src_post = self._SPproject(x_src_post, x_croods_post, spatial_shape_post, self.proj_post_blocks[i], divisor_post)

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

            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att = x_src_post.clone().mean(-1)
            #     features_att = features_att - features_att.min()
            #     show_voxel(x_croods_post[:, [2, 3, 1]].detach().float().cpu(), features_att)  #
        # if ifshow:
        #     from .show_points import show_voxel, show_voxel_win
        #     features_att = x_src_post.clone().mean(-1)
        #     features_att = features_att - features_att.min()
        #     show_voxel(x_croods_post[:, [2, 3, 1]].detach().float().cpu(), features_att)  #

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

            # src_Contraction = self.FFN_blocks[-1 - i](
            #     src_Contraction.permute(0, 2, 1, 3).reshape(b, n_post, self.heads*self.dim_head),
            #     x_post_feat[win_indices_post.long()]
            # ).reshape(b, n_post, self.heads, self.dim_head).permute(0, 2, 1, 3)

            src_Broadcast = self.softmax_att[i](attn_Broadcast.transpose(-1, -2)) @ src_Contraction  # [b, h, n2, c/h]
            src_Broadcast = rearrange(src_Broadcast, 'b h n k -> b n (h k)')


            x_pre_feat = x_src_l[-2 - i]
            x_pre_croods = x_croods_l[-2 - i]
            win_indices_pre, win_mask_pre = patch_index_l[-2 - i], patch_mask_l[-2 - i]

            # src_Broadcast = self.FFN_blocks[-1 - i](
            #     src_Broadcast,
            #     x_pre_feat[win_indices_pre.long()])

            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att = x_pre_feat.clone().mean(-1)
            #     features_att = features_att - features_att.min()
            #     show_voxel(x_pre_croods[:, [2, 3, 1]].detach().float().cpu(), features_att)  #

            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att = src_Broadcast.clone().mean(-1)
            #     features_att = features_att - features_att.min()
            #     show_voxel(x_pre_croods[:, [2, 3, 1]].detach().float().cpu(), features_att)  #

            src_Broadcast = self.FFN_blocks[-1 - i](
                x_pre_feat[win_indices_pre.long()],
                src_Broadcast
                )
            x_pre_feat_batch = x_pre_feat.clone()
            src_Broadcast_batch = x_pre_feat.clone()
            patch_mask_pre_plane = win_mask_pre.reshape(-1)
            patch_index_pre_plane_real = win_indices_pre.reshape(-1)[[patch_mask_pre_plane == 1]]
            src_Broadcast_patch = src_Broadcast.reshape(-1, c)[[patch_mask_pre_plane == 1]]
            src_Broadcast_batch[patch_index_pre_plane_real.long()] = src_Broadcast_patch

            # if ifshow:
            #     from .show_points import show_voxel, show_voxel_win
            #     features_att = src_Broadcast_batch.clone().mean(-1)
            #     features_att = features_att - features_att.min()
            #     show_voxel(x_pre_croods[:, [2, 3, 1]].detach().float().cpu(), features_att)  #

            # x_pre_feat_batch = self.FFN_blocks[-1 - i](x_pre_feat_batch, src_Broadcast_batch)
            # x_pre_feat_batch += src_Broadcast_batch
            x_pre_feat_batch = src_Broadcast_batch

            x_src_l[-2 - i] = x_pre_feat_batch


            # ###################################
            # src_Broadcast2 = self.FFN_blocks[-1 - i](
            #     x_pre_feat[win_indices_pre.long()],
            #     src_Broadcast
            #     )
            # src_Broadcast_batch2 = x_pre_feat.clone()
            # patch_mask_pre_plane = win_mask_pre.reshape(-1)
            # patch_index_pre_plane_real = win_indices_pre.reshape(-1)[[patch_mask_pre_plane == 1]]
            # src_Broadcast_patch2 = src_Broadcast2.reshape(-1, c)[[patch_mask_pre_plane == 1]]
            # src_Broadcast_batch2[patch_index_pre_plane_real.long()] = src_Broadcast_patch2
            # ###################################
            # x_pre_feat_batch3 = x_pre_feat.clone()
            # src_Broadcast_batch3 = x_pre_feat.clone()
            # patch_mask_pre_plane = win_mask_pre.reshape(-1)
            # patch_index_pre_plane_real = win_indices_pre.reshape(-1)[[patch_mask_pre_plane == 1]]
            # src_Broadcast_patch = src_Broadcast.reshape(-1, c)[[patch_mask_pre_plane == 1]]
            # src_Broadcast_batch3[patch_index_pre_plane_real.long()] = src_Broadcast_patch
            # x_pre_feat_batch3 = self.FFN_blocks[-1 - i](x_pre_feat_batch3, src_Broadcast_batch3)
            # ###################################


        x = x.replace_feature(x_src_l[0])

        # if ifshow:
        #     from .show_points import show_voxel, show_voxel_win
        #     features_att = x.features.clone().mean(-1)
        #     features_att = features_att - features_att.min()
        #     show_voxel(x.indices[:, [2, 3, 1]].detach().float().cpu(), features_att)  #


        x = self.sub_conv_out(x)

        # if ifshow:
        #     from .show_points import show_voxel, show_voxel_win
        #     features_att = x.features.clone().mean(-1)
        #     features_att = features_att - features_att.min()
        #     show_voxel(x.indices[:, [2, 3, 1]].detach().float().cpu(), features_att)  #

        return x

    def get_pos_embed(self, spatial_shape, coors, embed_layer, normalize_pos=True):
        '''
        Args:
        coors_in_win: shape=[N, 3], order: z, y, x
        # '''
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

    def _SPproject(self, x_src, x_croods, spatial_shape, proj_block, divisor):

        x_croods_sp = x_croods.clone()
        x_croods_sp[:, 1:4] = (x_croods_sp[:, 1:4] // divisor)
        x = spconv.SparseConvTensor(features=x_src, indices=x_croods_sp.clone().int(),
                                        spatial_shape=spatial_shape, batch_size=self.batch_size)
        x = proj_block(x)
        # x_src_pre, x_croods_pre = x_pre.features.clone(), x_pre.indices.clone().float()
        x_src = x.features.clone()

        return x_src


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
        # self.CSBA_U_block_y = CSBA_U_block(dim, down_scale_list, layers)
        self.l_min_P = l_min_P

    def forward(self, x, weight_coords_res):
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

        x_patche = self.CSBA_U_block_x(x, weight_coords_res[order_x].contiguous(), batch_id, o_p, l_min_P=self.l_min_P, ifshow = True)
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
        # features = x.features.clone()
        # features = features[order_y]
        # x = x.replace_feature(features.contiguous())
        #
        # indices = x.indices.clone()
        # indices = indices[order_y]
        # x.indices = indices.contiguous()
        # # x.indices[:, 0] = batch2patch_indices
        # # x.batch_size = o_p[-1]
        #
        # x_patche = self.CSBA_U_block_y(x, weight_coords_res[order_y].contiguous(), batch_id, o_p, l_min_P=self.l_min_P)
        # # x_patche = x_patches[0]
        # ######### 整合，恢复batch #########
        # # x_indices = x_patche.indices.clone()
        # # patch2batch_indices = get_batch_idx(x_indices, o_p, batch_id)
        # # x.indices[:, 0] = patch2batch_indices
        # # x.batch_size = len(o_p)-1
        #
        # x = x.replace_feature(x_patche.features.contiguous())
        #
        # indices = x.indices.clone()
        # indices[order_y] = indices.clone()
        # x.indices = indices.contiguous()
        # x.batch_size = batch_size_raw
        #
        # features = x.features.clone()
        # features[order_y] = features.clone()
        # x = x.replace_feature(features.contiguous())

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
        # Dataset geometry in XYZ order; plain tuples do not change checkpoint keys.
        self.voxel_size = tuple(kwargs['voxel_size'])
        self.point_cloud_range = tuple(kwargs['point_cloud_range'])

        self.sparse_shape = grid_size[::-1]  # + [1, 0, 0]
        # norm_fn = partial(nn.LayerNorm)
        norm_fn = partial(nn.BatchNorm1d)

        self.dim = dim = model_cfg.FEATURE_DIM

        self.window_size = model_cfg.WINDOW_SIZE
        self.down_scale_list = model_cfg.DOWN_SCALE
        self.group_size = model_cfg.GROUP_SIZE
        self.layers = model_cfg.CBSA_LAYERS

        self.window_shape = model_cfg.WINDOW_SHAPE

        down_scale_list = self.down_scale_list  # [x,y,z]

        self.CSBA_Net_1 = CSBA_Net(dim, down_scale_list, self.group_size, self.layers, self.window_shape,
                                   l_min_P=[0.1, 0.1, 0.1, 0.1])

        # self.down_1 = PatchMerging3D(self.dim, self.dim, down_scale=[2, 2, 2], norm_layer=norm_fn, diffusion=False,
        #                              diff_scale=0.2)
        self.down_1 = MeanMerging3D(self.dim, self.dim, down_scale=[2, 2, 2])

        # Down_block_list.append(WeightWinMerging3D(dim, dim, down_scale=down_scale_list[i],
        #                                           norm_layer=norm_fn_spconv, diffusion=diffusion_l[i], diff_scale=False))

        self.CSBA_Net_2 = CSBA_Net(dim, down_scale_list, self.group_size, self.layers, self.window_shape,
                                   l_min_P=[0.1, 0.1, 0.1, 0.1])
        # self.down_2 = PatchMerging3D(self.dim, self.dim, down_scale=[2, 2, 2], norm_layer=norm_fn, diffusion=False,
        #                              diff_scale=0.2)
        self.down_2 = MeanMerging3D(self.dim, self.dim, down_scale=[2, 2, 2])

        self.CSBA_Net_3 = CSBA_Net(dim, down_scale_list, self.group_size, self.layers, self.window_shape,
                                   l_min_P=[0.1, 0.1, 0.1, 0.1])

        self.num_point_features = dim

    def forward(self, batch_dict):
        voxel_features = batch_dict['voxel_features']
        voxel_coords = batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']

        voxel_coords_res = batch_dict['voxel_rescoords']
        gt_boxes = batch_dict.get('gt_boxes')
        # gt_boxes = None

        # from .show_points import show_voxel_hotmap
        # points_xyz = (voxel_coords[:, [3, 2, 1]] + voxel_coords_res[:, [2, 1, 0]]).detach().float()
        # features_att = voxel_features.detach().float().mean(-1)
        # for batch_index in range(batch_size):
        #     mask = voxel_coords[:, 0] == batch_index
        #     scene_gt = None if gt_boxes is None else gt_boxes[batch_index:batch_index + 1]
        #     show_voxel_hotmap(points_xyz[mask].cpu(), features_att[mask].cpu(), scene_gt,
        #                       voxel_size=self.voxel_size, point_cloud_range=self.point_cloud_range)


        x = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )

        device = x.features.device

        # from .show_points import show_voxel, show_voxel_win
        # features_att = voxel_features.clone().mean(-1)
        # features_att = features_att - features_att.min()
        # show_voxel((voxel_coords[:, [2, 3, 1]]+voxel_coords_res[:, [1, 2, 0]]).detach().float().cpu(), features_att)  #

        x1 = self.CSBA_Net_1(x, weight_coords_res = voxel_coords_res)


        # from .show_points import show_voxel_hotmap
        # points_xyz = (x1.indices.clone()[:, [3, 2, 1]] + voxel_coords_res[:, [2, 1, 0]]).detach().float()
        # features_att = x1.features.clone().detach().float().mean(-1)
        # for batch_index in range(batch_size):
        #     mask = voxel_coords[:, 0] == batch_index
        #     scene_gt = None if gt_boxes is None else gt_boxes[batch_index:batch_index + 1]
        #     show_voxel_hotmap(points_xyz[mask].cpu(), features_att[mask].cpu(), scene_gt,
        #                       voxel_size=self.voxel_size, point_cloud_range=self.point_cloud_range)

        x2, voxel_rescoords_2, _ = self.down_1(x1, voxel_coords_res)

        # from .show_points import show_voxel_hotmap
        # points_xyz = (x2.indices.clone()[:, [3, 2, 1]] + voxel_rescoords_2[:, [2, 1, 0]]).detach().float()
        # features_att = x2.features.clone().detach().float().mean(-1)
        # for batch_index in range(batch_size):
        #     mask = x2.indices[:, 0] == batch_index
        #     scene_gt = None if gt_boxes is None else gt_boxes[batch_index:batch_index + 1]
        #     show_voxel_hotmap(points_xyz[mask].cpu(), features_att[mask].cpu(), scene_gt,
        #                       voxel_size=tuple([self.voxel_size[0]*2,self.voxel_size[1]*2,self.voxel_size[2]*2]), point_cloud_range=self.point_cloud_range)

        x2 = self.CSBA_Net_2(x2, voxel_rescoords_2)

        # from .show_points import show_voxel_hotmap
        # points_xyz = (x2.indices.clone()[:, [3, 2, 1]] + voxel_rescoords_2[:, [2, 1, 0]]).detach().float()
        # features_att = x2.features.clone().detach().float().mean(-1)
        # for batch_index in range(batch_size):
        #     mask = x2.indices[:, 0] == batch_index
        #     scene_gt = None if gt_boxes is None else gt_boxes[batch_index:batch_index + 1]
        #     show_voxel_hotmap(points_xyz[mask].cpu(), features_att[mask].cpu(), scene_gt,
        #                       voxel_size=tuple([self.voxel_size[0]*2,self.voxel_size[1]*2,self.voxel_size[2]*2]), point_cloud_range=self.point_cloud_range)

        x3, voxel_rescoords_3, _ = self.down_2(x2, voxel_rescoords_2)

        # from .show_points import show_voxel, show_voxel_win
        # features_att = x3.features.clone().mean(-1)
        # features_att = features_att - features_att.min()
        # show_voxel((x3.indices[:, [2, 3, 1]]+voxel_rescoords_3[:, [1, 2, 0]]).detach().float().cpu(), features_att)  #

        x3 = self.CSBA_Net_3(x3, voxel_rescoords_3)


        # from .show_points import show_voxel, show_voxel_win
        # features_att = x1.features.clone().mean(-1)
        # features_att = features_att - features_att.min()+1
        # features_att = torch.log(features_att)
        # features_att = features_att - features_att.min()
        # show_voxel((x1.indices[:, [2, 3, 1]]+voxel_coords_res[:, [1, 2, 0]]).detach().float().cpu(), features_att)  #
        #
        # features_att = x2.features.clone().mean(-1)
        # features_att = features_att - features_att.min()+1
        # features_att = torch.log(features_att)
        # features_att = features_att - features_att.min()
        # show_voxel((x2.indices[:, [2, 3, 1]]+voxel_rescoords_2[:, [1, 2, 0]]).detach().float().cpu(), features_att)  #
        #
        # features_att = x3.features.clone().mean(-1)
        # features_att = features_att - features_att.min()+1
        # features_att = torch.log(features_att)
        # features_att = features_att - features_att.min()
        # show_voxel((x3.indices[:, [2, 3, 1]]+voxel_rescoords_3[:, [1, 2, 0]]).detach().float().cpu(), features_att)  #

        multi_scale_3d_features = {
            'x_conv1': x1,
            'x_conv2': x2,
            'x_conv3': x3,

        }
        batch_dict.update({
            'multi_scale_3d_features': multi_scale_3d_features,
            'multi_scale_3d_rescoords': {
                'x_conv1': voxel_coords_res,
                'x_conv2': voxel_rescoords_2,
                'x_conv3': voxel_rescoords_3,
            }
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


class MeanMerging3D(nn.Module):
    """Aggregate features and continuous coordinates with channel-mean weights.

    Inputs: features [N, C], coordinates [N, 4] in (batch, z, y, x).
    down_scale is (sx, sy, sz), in the same grid units as the coordinates.
    Each (batch, floor(z/sz), floor(y/sy), floor(x/sx)) emits one output.
    Response r_i = mean_c(feature_ic) is computed from the ORIGINAL features.
    Both outputs use r_i / sum(r) within their window; a near-zero signed
    response sum falls back to equal weights. Negative responses are retained,
    so the resulting signed centroid need not lie inside the window.

    Returns (features [M, C], coordinates [M, 4]), ordered by first input
    occurrence of each window. Coordinates stay continuous in the input grid.
    Legacy norm/diffusion/min_P arguments are accepted but do not transform,
    filter or synthesize input points.
    """

    def __init__(self, dim, out_dim=-1, down_scale=(2, 2, 2),
                 norm_layer=nn.LayerNorm, diffusion=False, diff_scale=0.2):
        super().__init__()

        self.sub_conv = spconv.SparseSequential(
            SparseBasicBlock(dim, dim, norm_fn=norm_layer),
            SparseBasicBlock(dim, dim, norm_fn=norm_layer),
            # spconv.SubMConv3d(dim, dim, 3, bias=False, indice_key='subm'),
            # nn.LayerNorm(dim),
            # nn.GELU(),
            nn.Identity()
        )

        self.dim = dim
        if len(down_scale) != 3 or any(not math.isfinite(float(s)) or float(s) <= 0
                                       for s in down_scale):
            raise ValueError("down_scale must contain three finite positive XYZ extents")
        self.down_scale = tuple(float(s) for s in down_scale)
        self.eps = 1e-6

    # def forward(self, spatial_shape, x_feat, x_coords):

    def forward(self, x, voxel_coords_res):

        # from .show_points import show_voxel, show_voxel_win
        # features_att = x.features.clone().mean(-1)
        # features_att = features_att - features_att.min()+1
        # features_att = torch.log(features_att)
        # features_att = features_att - features_att.min()
        # show_voxel((x.indices[:, [2, 3, 1]]+voxel_coords_res[:, [1, 2, 0]]).detach().float().cpu(), features_att)  #

        x = self.sub_conv(x)

        # from .show_points import show_voxel, show_voxel_win
        # features_att = x.features.clone().mean(-1)
        # features_att = features_att - features_att.min()+1
        # features_att = torch.log(features_att)
        # features_att = features_att - features_att.min()
        # show_voxel((x.indices[:, [2, 3, 1]]+voxel_coords_res[:, [1, 2, 0]]).detach().float().cpu(), features_att)  #


        x_indices = x.indices
        x_feat = x.features


        x_coords = x_indices.to(voxel_coords_res)
        x_coords[:, 1:] = x_coords[:, 1:]+voxel_coords_res

        spatial_shape = x.spatial_shape

        if x_feat.ndim != 2 or x_feat.shape[1] != self.dim:
            raise ValueError("x_feat must have shape [N, dim]")
        if x_coords.shape != (x_feat.shape[0], 4):
            raise ValueError("x_coords must have shape [N, 4] in batch, Z, Y, X order")
        if not x_feat.is_floating_point():
            raise TypeError("x_feat must be floating point")
        if x_feat.device != x_coords.device:
            raise ValueError("features and coordinates must be on the same device")

        # FP32 accumulation for half inputs; retain FP64 for precision checks.
        feature_dtype = torch.float64 if x_feat.dtype == torch.float64 else torch.float32
        coordinate_dtype = torch.float64 if voxel_coords_res.dtype == torch.float64 else torch.float32

        features = x_feat.to(feature_dtype)
        coordinates = x_coords[:, 1:].to(coordinate_dtype)
        if not x_feat.shape[0]:
            return x_feat.clone(), x_coords.to(coordinate_dtype).clone()

        scale_zyx = coordinates.new_tensor(self.down_scale[::-1])
        window_zyx = torch.floor(coordinates / scale_zyx).long()
        keys = torch.cat((x_coords[:, :1].long(), window_zyx), dim=1)
        unique_keys, inverse, counts = torch.unique(
            keys, dim=0, return_inverse=True, return_counts=True)
        num_windows = unique_keys.shape[0]

        response = features.mean(dim=-1)
        response[:] = 1

        response_sum = features.new_zeros(num_windows).index_add(0, inverse, response)
        valid = response_sum.abs() > self.eps
        denominator = torch.where(valid, response_sum, torch.ones_like(response_sum))
        weights = response / denominator[inverse]
        weights = torch.where(valid[inverse], weights,
                              counts[inverse].to(feature_dtype).reciprocal())

        merged_features = features.new_zeros((num_windows, self.dim)).index_add(
            0, inverse, features * weights[:, None])
        centers = coordinates.new_zeros((num_windows, 3)).index_add(
            0, inverse, coordinates * weights.to(coordinate_dtype)[:, None])
        merged_coords = torch.cat((unique_keys[:, :1].to(coordinate_dtype), centers), dim=1)

        # Keep input spatial ordering, independent of feature response magnitude.
        first = torch.full((num_windows,), len(x_feat), device=x_feat.device, dtype=torch.long)
        first.scatter_reduce_(0, inverse, torch.arange(len(x_feat), device=x_feat.device),
                              reduce="amin", include_self=True)
        order = first.argsort()

        # return (merged_features[order].to(x_feat.dtype).contiguous(),
        #         merged_coords[order].contiguous())

        merged_coords = merged_coords[order].contiguous()
        voxel_coords = merged_coords.clone()
        voxel_coords[:,1:] = merged_coords[:,1:]//2
        merged_rescoords_res = (merged_coords[:,1:]%2)/2

        x_merge = spconv.SparseConvTensor(
            features=merged_features[order].to(x_feat.dtype).contiguous(),
            indices=voxel_coords.int().contiguous(),
            spatial_shape=[(int(size) + 1) // 2 for size in x.spatial_shape],
            batch_size=x.batch_size,
        )
        return x_merge, merged_rescoords_res, order


