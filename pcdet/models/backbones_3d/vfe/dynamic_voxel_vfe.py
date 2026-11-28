import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_scatter
except Exception as e:
    # Incase someone doesn't want to use dynamic pillar vfe and hasn't installed torch_scatter
    pass

from .vfe_template import VFETemplate
from .dynamic_pillar_vfe import PFNLayerV2


class DynamicVoxelVFE(VFETemplate):
    output_centroid = False

    def __init__(self, model_cfg, num_point_features, voxel_size, grid_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)

        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ
        num_point_features += 6 if self.use_absolute_xyz else 3
        if self.with_distance:
            num_point_features += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        assert len(self.num_filters) > 0
        num_filters = [num_point_features] + list(self.num_filters)

        pfn_layers = []
        for i in range(len(num_filters) - 1):
            in_filters = num_filters[i]
            out_filters = num_filters[i + 1]
            pfn_layers.append(
                PFNLayerV2(in_filters, out_filters, self.use_norm, last_layer=(i >= len(num_filters) - 2))
            )
        self.pfn_layers = nn.ModuleList(pfn_layers)

        self.voxel_x = voxel_size[0]
        self.voxel_y = voxel_size[1]
        self.voxel_z = voxel_size[2]
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        self.scale_xyz = grid_size[0] * grid_size[1] * grid_size[2]
        self.scale_yz = grid_size[1] * grid_size[2]
        self.scale_z = grid_size[2]

        # Follow model.to(device), without adding geometry to checkpoint keys.
        self.register_buffer('grid_size', torch.as_tensor(grid_size, dtype=torch.long), persistent=False)
        self.register_buffer('voxel_size', torch.as_tensor(voxel_size, dtype=torch.float32), persistent=False)
        self.register_buffer('point_cloud_range', torch.as_tensor(point_cloud_range, dtype=torch.float32), persistent=False)

    def get_output_feature_dim(self):
        return self.num_filters[-1]

    def forward(self, batch_dict, **kwargs):
        points = batch_dict['points'] # (batch_idx, x, y, z, i, e)

        points_grid = (points[:, 1:4] - self.point_cloud_range[:3]) / self.voxel_size
        points_coords = torch.floor(points_grid).long()
        mask = ((points_coords >= 0) & (points_coords < self.grid_size[[0,1,2]])).all(dim=1)
        points = points[mask]
        points_coords = points_coords[mask]
        points_xyz = points[:, [1, 2, 3]].contiguous()

        merge_coords = points[:, 0].long() * self.scale_xyz + \
                       points_coords[:, 0] * self.scale_yz + \
                       points_coords[:, 1] * self.scale_z + \
                       points_coords[:, 2]

        unq_coords, unq_inv, unq_cnt = torch.unique(merge_coords, return_inverse=True, return_counts=True, dim=0)

        points_mean = torch_scatter.scatter_mean(points_xyz, unq_inv, dim=0)
        f_cluster = points_xyz - points_mean[unq_inv, :]

        f_center = torch.zeros_like(points_xyz)
        f_center[:, 0] = points_xyz[:, 0] - (points_coords[:, 0].to(points_xyz.dtype) * self.voxel_x + self.x_offset)
        f_center[:, 1] = points_xyz[:, 1] - (points_coords[:, 1].to(points_xyz.dtype) * self.voxel_y + self.y_offset)
        # f_center[:, 2] = points_xyz[:, 2] - self.z_offset
        f_center[:, 2] = points_xyz[:, 2] - (points_coords[:, 2].to(points_xyz.dtype) * self.voxel_z + self.z_offset)

        if self.use_absolute_xyz:
            features = [points[:, 1:], f_cluster, f_center]
        else:
            features = [points[:, 4:], f_cluster, f_center]

        if self.with_distance:
            points_dist = torch.norm(points[:, 1:4], 2, dim=1, keepdim=True)
            features.append(points_dist)
        features = torch.cat(features, dim=-1)

        for pfn in self.pfn_layers:
            features = pfn(features, unq_inv)

        # generate voxel coordinates
        voxel_coords = torch.stack((unq_coords // self.scale_xyz,
                                    (unq_coords % self.scale_xyz) // self.scale_yz,
                                    (unq_coords % self.scale_yz) // self.scale_z,
                                    unq_coords % self.scale_z), dim=1)
        voxel_coords = voxel_coords[:, [0, 3, 2, 1]].int().contiguous()

        batch_dict['pillar_features'] = batch_dict['voxel_features'] = features
        batch_dict['voxel_coords'] = voxel_coords
        if self.output_centroid:
            # Average local offsets from the SAME grid coordinates used for
            # grouping. Averaging absolute XYZ first can accumulate enough
            # roundoff to move the computed centroid outside its voxel.
            local_xyz = points_grid[mask] - points_coords.to(points_grid.dtype)
            residual_xyz = torch_scatter.scatter_mean(local_xyz, unq_inv, dim=0)
            # Even a mean of values < 1 can round to 1 during reduction.
            # Use the nearest representable value below 1, not a fixed epsilon.
            upper = torch.nextafter(residual_xyz.new_tensor(1.), residual_xyz.new_tensor(0.))
            residual_xyz = residual_xyz.clamp(min=0., max=upper)
            batch_dict['voxel_rescoords'] = residual_xyz[:, [2, 1, 0]].contiguous()

        return batch_dict


class DynamicVoxelCentroidVFE(DynamicVoxelVFE):
    """Dynamic PFN features with the geometric centroid of each occupied voxel.

    Uses all in-range points in batch_dict['points'], before any hard-voxel
    point-count truncation. Every point has equal weight.

    Outputs:
        voxel_coords: int32 [N, 4], (batch, z, y, x), lower voxel corner indices.
        voxel_rescoords: floating [N, 3], (dz, dy, dx), in voxel-size units
            relative to that corner (each component is strictly in [0, 1)).
        voxel_features / pillar_features: unchanged PFN features [N, C].

    Continuous centroid in grid ZYX coordinates:
        voxel_coords[:, 1:] + voxel_rescoords
    Physical XYZ centroid:
        (voxel_coords[:, [3, 2, 1]] + voxel_rescoords[:, [2, 1, 0]])
        * voxel_size + point_cloud_range[:3]

    Sparse indexing must continue to use the integer voxel_coords. Consumers
    of continuous geometry must explicitly add voxel_rescoords; this class
    does not change backbone position embeddings or window merging.
    """

    output_centroid = True
