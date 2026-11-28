"""Read unprocessed LiDAR scenes and annotations in OpenPCDet coordinates."""

from pathlib import Path
import pickle

import numpy as np


DATASETS = {'KittiDataset': 'kitti', 'ONCEDataset': 'once', 'NuScenesDataset': 'nusc'}


def read_points(path, dataset):
    path = Path(path)
    if path.suffix == '.npy':
        points = np.load(path, allow_pickle=False)
        expected = 5 if dataset == 'nusc' else 4
        if points.ndim != 2 or points.shape[1] != expected:
            raise ValueError('%s must contain [N, %d] model input features' % (path, expected))
        return points.astype(np.float32)
    if path.suffix != '.bin':
        raise ValueError('Unsupported point cloud format: %s' % path)
    width = 5 if dataset == 'nusc' else 4
    points = np.fromfile(path, dtype=np.float32)
    if points.size % width:
        raise ValueError('%s does not contain %d float32 values per point' % (path, width))
    points = points.reshape(-1, width)
    if dataset == 'nusc':
        # Raw nuScenes channel 5 is the ring index. The model expects time lag.
        points[:, 4] = 0
    return points


def camera_boxes_to_lidar(locations, dimensions, headings, calib):
    """KITTI dimensions are [length, height, width], locations are bottom centers."""
    locations = np.asarray(locations, dtype=np.float32).reshape(-1, 3)
    dimensions = np.asarray(dimensions, dtype=np.float32).reshape(-1, 3)
    centers = calib.rect_to_lidar(locations)
    centers[:, 2] += dimensions[:, 1] / 2
    return np.column_stack((centers, dimensions[:, [0, 2, 1]],
                            -np.asarray(headings) - np.pi / 2)).astype(np.float32)


class SceneSource:
    def __init__(self, dataset, root, info_paths=(), data_path=None, ext='.bin',
                 split='val', version=None, max_sweeps=1):
        self.dataset = dataset
        self.root = Path(root).expanduser().resolve()
        if (dataset == 'nusc' and version and not (self.root / 'samples').is_dir()
                and (self.root / version).is_dir()):
            self.root = self.root / version
        self.split = split
        self.max_sweeps = max_sweeps
        self.records = []
        for path in info_paths:
            path = Path(path).expanduser()
            if not path.is_absolute():
                path = self.root / path
            with path.open('rb') as handle:
                infos = pickle.load(handle)
            if isinstance(infos, dict):
                infos = infos['infos']
            self.records.extend(self._record(info) for info in infos)
        if data_path is not None:
            requested = Path(data_path).expanduser().resolve()
            if not requested.exists():
                raise FileNotFoundError(requested)
            files = sorted(requested.glob('*' + ext)) if requested.is_dir() else [requested]
            by_path = {record['path'].resolve(): record for record in self.records}
            selected = []
            for path in files:
                record = by_path.get(path.resolve())
                if record is None:
                    matches = [r for r in self.records if r['path'].name == path.name]
                    if len(matches) > 1:
                        raise ValueError('Ambiguous frame %s; use its original sequence path' % path.name)
                    record = dict(matches[0]) if matches else self._raw_record(path)
                    record['path'] = path
                selected.append(record)
            self.records = selected
        if not self.records:
            raise ValueError('No scenes found; provide dataset infos or --data_path')

    def _record(self, info):
        if self.dataset == 'kitti':
            frame = str(info['point_cloud']['lidar_idx'])
            path = self.root / ('testing' if self.split == 'test' else 'training') / 'velodyne' / (frame + '.bin')
            scene_id = frame
        elif self.dataset == 'once':
            frame, sequence = str(info['frame_id']), str(info['sequence_id'])
            path = self.root / 'data' / sequence / 'lidar_roof' / (frame + '.bin')
            scene_id = sequence + '/' + frame
        else:
            path = self.root / info['lidar_path']
            frame, scene_id = path.stem, str(info['token'])
        return dict(info=info, path=path, frame_id=frame, scene_id=scene_id)

    def _raw_record(self, path):
        scene_id = path.stem
        if self.dataset == 'once' and path.parent.name == 'lidar_roof':
            scene_id = path.parent.parent.name + '/' + path.stem
        return dict(info={}, path=path, frame_id=path.stem, scene_id=scene_id)

    def __len__(self):
        return len(self.records)

    def find_frame(self, frame_id):
        matches = [i for i, record in enumerate(self.records)
                   if frame_id in (record['scene_id'], record['frame_id'], record['path'].name)]
        if len(matches) != 1:
            raise ValueError('Frame %s matched %d scenes; use ONCE sequence/frame or nuScenes token' %
                             (frame_id, len(matches)))
        return matches[0]

    def load(self, index):
        record = self.records[index]
        info = record['info']
        points = read_points(record['path'], self.dataset)
        boxes, names = np.empty((0, 7), dtype=np.float32), np.empty(0, dtype=str)
        scene = dict(record, points=points, gt_boxes=boxes, gt_names=names, has_gt=False)
        if self.dataset == 'kitti':
            self._load_kitti(scene)
        elif self.dataset == 'once' and 'annos' in info:
            scene.update(gt_boxes=np.asarray(info['annos']['boxes_3d'], dtype=np.float32).reshape(-1, 7),
                         gt_names=np.asarray(info['annos']['name']), has_gt=True)
        elif self.dataset == 'nusc':
            scene['metadata'] = {'token': info.get('token', record['frame_id'])}
            if 'gt_boxes' in info:
                scene.update(gt_boxes=np.asarray(info['gt_boxes'], dtype=np.float32)[:, :7].copy(),
                             gt_names=np.asarray(info['gt_names']), has_gt=True)
            clouds = [points]
            # Use the nearest available sweeps deterministically, in the reference LiDAR frame.
            sweeps = sorted(info.get('sweeps', []), key=lambda s: abs(s['time_lag']))
            for sweep in sweeps[:self.max_sweeps - 1]:
                cloud = read_points(self.root / sweep['lidar_path'], 'nusc')
                cloud = cloud[~((np.abs(cloud[:, 0]) < 1) & (np.abs(cloud[:, 1]) < 1))]
                transform = sweep.get('transform_matrix')
                if transform is not None:
                    homogeneous = np.column_stack((cloud[:, :3], np.ones(len(cloud))))
                    cloud[:, :3] = (homogeneous @ np.asarray(transform).T)[:, :3]
                cloud[:, 4] = sweep['time_lag']
                clouds.append(cloud)
            scene['points'] = np.concatenate(clouds, axis=0)
        if len(scene['gt_boxes']) != len(scene['gt_names']):
            raise ValueError('Ground-truth boxes/names do not align for %s' % scene['scene_id'])
        return scene

    def _load_kitti(self, scene):
        from pcdet.utils.calibration_kitti import Calibration
        info = scene['info']
        calib_file = scene['path'].parent.parent / 'calib' / (scene['frame_id'] + '.txt')
        if 'calib' in info:
            c = info['calib']
            calib = Calibration(dict(P2=c['P2'][:3, :4], R0=c['R0_rect'][:3, :3],
                                     Tr_velo2cam=c['Tr_velo_to_cam'][:3, :4]))
        elif calib_file.exists():
            calib = Calibration(calib_file)
        else:
            calib = None
        scene['calib'] = calib
        scene['image_shape'] = info.get('image', {}).get('image_shape')
        if 'annos' in info:
            if calib is None:
                raise ValueError('KITTI camera annotations require calibration')
            annos = info['annos']
            keep = np.asarray(annos['name']) != 'DontCare'
            scene.update(gt_boxes=camera_boxes_to_lidar(annos['location'][keep], annos['dimensions'][keep],
                                                        annos['rotation_y'][keep], calib),
                         gt_names=np.asarray(annos['name'])[keep], has_gt=True)
        else:
            label_file = scene['path'].parent.parent / 'label_2' / (scene['frame_id'] + '.txt')
            if label_file.exists() and calib is not None:
                from pcdet.utils.object3d_kitti import get_objects_from_label
                objects = [obj for obj in get_objects_from_label(label_file) if obj.cls_type != 'DontCare']
                scene.update(gt_boxes=camera_boxes_to_lidar([o.loc for o in objects],
                             [[o.l, o.h, o.w] for o in objects], [o.ry for o in objects], calib),
                             gt_names=np.asarray([o.cls_type for o in objects]), has_gt=True)


class PredictionIndex:
    """Match saved OpenPCDet result.pkl records by token/frame, never by list order."""
    def __init__(self, path):
        with Path(path).open('rb') as handle:
            records = pickle.load(handle)
        if isinstance(records, dict):
            records = [dict(value, frame_id=key) for key, value in records.items()]
        self.records = records
        self.index = {}
        for i, record in enumerate(records):
            keys = {str(record[key]) for key in ('frame_id', 'scene_id', 'token') if key in record}
            token = record.get('metadata', {}).get('token')
            if token:
                keys.add(str(token))
            if 'sequence_id' in record and 'frame_id' in record:
                keys.add(str(record['sequence_id']) + '/' + str(record['frame_id']))
            for key in keys:
                self.index.setdefault(key, []).append(i)

    def lookup(self, scene):
        for key in (scene['scene_id'], scene['frame_id']):
            indices = self.index.get(key, [])
            if len(indices) > 1:
                raise ValueError('Prediction key %s is ambiguous' % key)
            if indices:
                record = self.records[indices[0]]
                boxes = next((record[k] for k in ('pred_boxes', 'boxes_lidar', 'boxes_3d') if k in record), None)
                if boxes is None:
                    raise ValueError('Predictions must contain LiDAR boxes: pred_boxes/boxes_lidar/boxes_3d')
                return dict(boxes=boxes, scores=record.get('pred_scores', record.get('score')),
                            labels=record.get('pred_labels'), names=record.get('name'))
        return None
