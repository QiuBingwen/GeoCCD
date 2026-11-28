import torch
import torch.nn as nn
from ....utils.spconv_utils import replace_feature, spconv
import torch_scatter

class Dense_multi_scale_map2bev(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        Returns:
            batch_dict:
                spatial_features:

        """

        multi_scale_3d_features = batch_dict['multi_scale_3d_features']



        multi_scale_Dense_features = {}
        for scale_3d_feature in multi_scale_3d_features:
            spconv_tensor = multi_scale_3d_features[scale_3d_feature]

            dense_features = spconv_tensor.dense().sum(dim=2)

            multi_scale_Dense_features.update({scale_3d_feature:dense_features})

        batch_dict.update({
            'multi_scale_Dense_features': multi_scale_Dense_features
        })


        key = list(multi_scale_Dense_features.keys())
        spatial_features = multi_scale_Dense_features[key[0]]
        batch_dict['spatial_features'] = spatial_features

        return batch_dict

class Sparse_multi_scale_map2bev(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        Returns:
            batch_dict:
                spatial_features:

        """

        multi_scale_3d_features = batch_dict['multi_scale_3d_features']

        batch_dict.update({
            'multi_scale_Sparse_features': {
            }
        })

        keys = list(multi_scale_3d_features.keys())

        multi_scale_Sparse_features = {}
        for key in keys:
            spconv_tensor_3D = multi_scale_3d_features[key]



            ##########

            spatial_shape_3d = spconv_tensor_3D.spatial_shape  # [Z, Y, X]
            indices_3d = spconv_tensor_3D.indices  # [N, 4] (batch, z, y, x)
            features_3d = spconv_tensor_3D.features  # [N, C]

            # ======================
            # 1. 去掉 z 维度 → 2D 索引 [batch, y, x]
            # ======================
            indices_2d = torch.cat([
                indices_3d[:, 0:1],  # batch
                indices_3d[:, 2:3],  # y
                indices_3d[:, 3:4]  # x
            ], dim=1)

            spatial_shape_2d = [spatial_shape_3d[1], spatial_shape_3d[2]]  # [Y, X]
            H, W = spatial_shape_2d  # 方便理解

            # ======================
            # 2. 把 2D 坐标编码成一维，用于去重求和
            # ======================
            indices_2d_plane = indices_2d[:, 0] * H * W + indices_2d[:, 1] * W + indices_2d[:, 2]

            # ======================
            # 3. 同坐标特征求和（核心操作）
            # ======================
            unq_coords, unq_inv = torch.unique(indices_2d_plane, return_inverse=True, dim=0)
            features_2d = torch_scatter.scatter_add(features_3d, unq_inv, dim=0)

            # ======================
            # 4. 正确解码回 2D 坐标 [batch, y, x]
            # ======================
            batch = unq_coords // (H * W)
            y = (unq_coords % (H * W)) // W
            x = unq_coords % W

            voxel_coords = torch.stack([batch, y, x], dim=1)
            # voxel_coords = torch.stack([batch, x, y], dim=1)

            # ======================
            # 5. 构建最终 2D 稀疏张量
            # ======================
            spconv_tensor_2D = spconv.SparseConvTensor(
                features=features_2d.contiguous(),
                indices=voxel_coords.int().contiguous(),
                spatial_shape=spatial_shape_2d,
                batch_size=spconv_tensor_3D.batch_size
            )

            # ####################
            # upsample = spconv.SparseSequential(
            #     spconv.SparseConvTranspose2d(128, 128, kernel_size=1, stride=1, padding=0, bias=False),
            #     nn.ReLU()
            # ).cuda()
            # spconv_tensor_2D_up = upsample(spconv_tensor_2D)
            #
            #
            # from ...backbones_3d.show_points import show_voxel
            # voxel_coords_show = spconv_tensor_2D_up.indices.clone()
            # addcuncum = torch.ones(voxel_coords_show.size()[0])
            # energy = torch.cumsum(addcuncum, dim=0)  # voxel在第几个group第几个值
            # show_voxel(voxel_coords_show[voxel_coords_show[:, 0] == 0][:, [1, 2, 0]].float().cpu(), energy[voxel_coords_show.cpu()[:, 0] == 0]) #

            # ####################

            multi_scale_Sparse_features.update({key: spconv_tensor_2D})


        batch_dict['multi_scale_Sparse_features'].update(multi_scale_Sparse_features)


        key = list(multi_scale_Sparse_features.keys())
        Sparse_features = multi_scale_Sparse_features[key[-1]]

        batch_dict.update({
            'Sparse_spatial_features': Sparse_features
        })
        # batch_dict.update({
        #     'Sparse_spatial_features': Sparse_features
        # })

        spatial_features = Sparse_features.dense()
        batch_dict['spatial_features'] = spatial_features

        # fpn_dense_features = {}
        # for key in keys:
        #     fpn_dense_features.update({key: Sparse_features.dense()})
        #
        # batch_dict.update({
        #     'fpn_dense_features': fpn_dense_features
        # })

        return batch_dict


class Dense_fpn_map2bev(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        Returns:
            batch_dict:
                spatial_features:

        """

        multi_scale_3d_features = batch_dict['multi_scale_3d_features']

        batch_dict.update({
            'multi_scale_Sparse_features': {
            }
        })

        keys = list(multi_scale_3d_features.keys())

        multi_scale_Sparse_features = {}
        for key in keys:
            spconv_tensor_3D = multi_scale_3d_features[key]
            ##########
            spatial_shape_3d = spconv_tensor_3D.spatial_shape  # [Z, Y, X]
            indices_3d = spconv_tensor_3D.indices  # [N, 4] (batch, z, y, x)
            features_3d = spconv_tensor_3D.features  # [N, C]
            # 去掉 z 维度 → 2D 索引 [batch, y, x]
            indices_2d = torch.cat([
                indices_3d[:, 0:1],  # batch
                indices_3d[:, 2:3],  # y
                indices_3d[:, 3:4]  # x
            ], dim=1)
            spatial_shape_2d = [spatial_shape_3d[1], spatial_shape_3d[2]]  # [Y, X]
            H, W = spatial_shape_2d  # 方便理解
            # 把 2D 坐标编码成一维，用于去重求和
            indices_2d_plane = indices_2d[:, 0] * H * W + indices_2d[:, 1] * W + indices_2d[:, 2]
            # 同坐标特征求和
            unq_coords, unq_inv = torch.unique(indices_2d_plane, return_inverse=True, dim=0)
            features_2d = torch_scatter.scatter_add(features_3d, unq_inv, dim=0)
            # 正确解码回 2D 坐标 [batch, y, x]
            batch = unq_coords // (H * W)
            y = (unq_coords % (H * W)) // W
            x = unq_coords % W
            voxel_coords = torch.stack([batch, y, x], dim=1)
            # voxel_coords = torch.stack([batch, x, y], dim=1)
            # 构建最终 2D 稀疏张量
            spconv_tensor_2D = spconv.SparseConvTensor(
                features=features_2d.contiguous(),
                indices=voxel_coords.int().contiguous(),
                spatial_shape=spatial_shape_2d,
                batch_size=spconv_tensor_3D.batch_size
            )
            multi_scale_Sparse_features.update({key: spconv_tensor_2D})


        batch_dict['multi_scale_Sparse_features'].update(multi_scale_Sparse_features)

        fpn_dense_features = {}
        for key in keys:
            fpn_dense_features.update({key: multi_scale_Sparse_features[key].dense()})

        batch_dict.update({
            'fpn_dense_features': fpn_dense_features
        })

        return batch_dict



class Sparse_map2bev(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        Returns:
            batch_dict:
                spatial_features:

        """

        multi_scale_3d_features = batch_dict['encoded_spconv_tensor']


        spconv_tensor_3D = multi_scale_3d_features

        ##########

        spatial_shape_3d = spconv_tensor_3D.spatial_shape  # [Z, Y, X]
        indices_3d = spconv_tensor_3D.indices  # [N, 4] (batch, z, y, x)
        features_3d = spconv_tensor_3D.features  # [N, C]

        # ======================
        # 1. 去掉 z 维度 → 2D 索引 [batch, y, x]
        # ======================
        indices_2d = torch.cat([
            indices_3d[:, 0:1],  # batch
            indices_3d[:, 2:3],  # y
            indices_3d[:, 3:4]  # x
        ], dim=1)

        spatial_shape_2d = [spatial_shape_3d[1], spatial_shape_3d[2]]  # [Y, X]
        H, W = spatial_shape_2d  # 方便理解

        # ======================
        # 2. 把 2D 坐标编码成一维，用于去重求和
        # ======================
        indices_2d_plane = indices_2d[:, 0] * H * W + indices_2d[:, 1] * W + indices_2d[:, 2]

        # ======================
        # 3. 同坐标特征求和（核心操作）
        # ======================
        unq_coords, unq_inv = torch.unique(indices_2d_plane, return_inverse=True, dim=0)
        features_2d = torch_scatter.scatter_add(features_3d, unq_inv, dim=0)

        # ======================
        # 4. 正确解码回 2D 坐标 [batch, y, x]
        # ======================
        batch = unq_coords // (H * W)
        y = (unq_coords % (H * W)) // W
        x = unq_coords % W

        voxel_coords = torch.stack([batch, y, x], dim=1)
        # voxel_coords = torch.stack([batch, x, y], dim=1)

        # ======================
        # 5. 构建最终 2D 稀疏张量
        # ======================
        spconv_tensor_2D = spconv.SparseConvTensor(
            features=features_2d.contiguous(),
            indices=voxel_coords.int().contiguous(),
            spatial_shape=spatial_shape_2d,
            batch_size=spconv_tensor_3D.batch_size
        )


        batch_dict.update({
            'Sparse_spatial_features': spconv_tensor_2D
        })


        return batch_dict

