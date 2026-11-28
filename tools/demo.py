"""Visualize KITTI, ONCE and nuScenes LiDAR scenes, ground truth and detections.

See tools/DEMO_VISUALIZATION.md for dataset layouts and command examples.
"""
import argparse
import copy
import importlib.util
import logging
import os
from pathlib import Path
import re
import sys

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TOOLS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from visual_utils.demo_data import DATASETS, SceneSource, PredictionIndex
from visual_utils.scene_utils import box_array, valid_boxes, filter_predictions, write_scene_html


def existing_path(value, *bases):
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [Path.cwd() / path] + [base / path for base in bases]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError('Path not found: %s (checked %s)' % (value, ', '.join(map(str, candidates))))


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cfg_file', required=True, help='Detector YAML, e.g. tools/cfgs/CBSA_Linear_1layer/kitti_CBSA.yaml')
    parser.add_argument('--dataset', choices=['auto', 'kitti', 'once', 'nusc', 'nuscenes'], default='auto')
    parser.add_argument('--data_root', help='Dataset root; overrides DATA_CONFIG.DATA_PATH')
    parser.add_argument('--data_path', help='Optional single point cloud or flat point-cloud directory (legacy demo mode)')
    parser.add_argument('--info_path', nargs='+', help='Override info pickle(s); relative paths are under the dataset root')
    parser.add_argument('--split', choices=['train', 'val', 'test'], help='Default: configured evaluation split')
    parser.add_argument('--version', help='nuScenes version, e.g. v1.0-mini or v1.0-trainval')
    parser.add_argument('--num_sweeps', type=int, help='nuScenes total sweeps, including current frame; default MAX_SWEEPS')
    parser.add_argument('--ext', choices=['.bin', '.npy'], default='.bin')
    parser.add_argument('--frame_id', help='KITTI ID, ONCE sequence/frame or frame ID, nuScenes token or file stem')
    parser.add_argument('--start_idx', type=int, default=0)
    parser.add_argument('--num_samples', type=int, default=1, help='Frames to display; -1 means all remaining frames')
    predictions = parser.add_mutually_exclusive_group()
    predictions.add_argument('--ckpt', help='Matching trained checkpoint; run CUDA inference')
    predictions.add_argument('--predictions', help='Existing OpenPCDet result.pkl, matched by frame ID/token')
    parser.add_argument('--score_thresh', type=float, default=0.3)
    parser.add_argument('--backend', choices=['auto', 'open3d', 'mayavi', 'html'], default='auto')
    parser.add_argument('--output_dir', default=str(ROOT_DIR / 'output/demo'), help='HTML export directory')
    parser.add_argument('--max_points', type=int, default=200000, help='Display limit only; 0 shows all scene points')
    parser.add_argument('--point_size', type=float, default=1.5)
    args = parser.parse_args(argv)
    if args.start_idx < 0 or args.num_samples == 0 or args.num_samples < -1:
        parser.error('start_idx must be >= 0; num_samples must be positive or -1')
    if not 0 <= args.score_thresh <= 1 or args.max_points < 0 or args.point_size <= 0:
        parser.error('score_thresh must be in [0,1], max_points >= 0, point_size > 0')
    if args.num_sweeps is not None and args.num_sweeps < 1:
        parser.error('num_sweeps must be >= 1')
    args.cfg_file = existing_path(args.cfg_file, TOOLS_DIR, ROOT_DIR)
    # Repository YAML base paths are relative to tools/, regardless of launch directory.
    from pcdet.config import cfg, cfg_from_yaml_file
    config = copy.deepcopy(cfg)
    previous = Path.cwd()
    try:
        os.chdir(TOOLS_DIR)
        cfg_from_yaml_file(args.cfg_file, config)
    finally:
        os.chdir(previous)
    dataset = DATASETS.get(config.DATA_CONFIG.DATASET)
    if dataset is None:
        parser.error('This demo supports KittiDataset, ONCEDataset and NuScenesDataset')
    requested = 'nusc' if args.dataset == 'nuscenes' else args.dataset
    if requested != 'auto' and requested != dataset:
        parser.error('--dataset does not match DATA_CONFIG.DATASET')
    args.dataset = dataset
    return args, config


def build_source(args, config, logger):
    data_cfg = config.DATA_CONFIG
    if args.data_root:
        root = existing_path(args.data_root)
    else:
        try:
            root = existing_path(data_cfg.DATA_PATH, TOOLS_DIR, ROOT_DIR)
        except FileNotFoundError:
            if not args.data_path:
                raise
            raw = existing_path(args.data_path)
            folder = raw if raw.is_dir() else raw.parent
            if folder.name == 'velodyne' and args.dataset == 'kitti':
                root = folder.parent.parent
            elif folder.name == 'lidar_roof' and args.dataset == 'once':
                root = folder.parent.parent.parent
            elif folder.name == 'LIDAR_TOP' and args.dataset == 'nusc':
                root = folder.parent.parent
            else:
                root = folder
    version = args.version or data_cfg.get('VERSION')
    info_root = (root / version if args.dataset == 'nusc' and version and
                 not (root / 'samples').is_dir() and (root / version).is_dir() else root)
    split = args.split or data_cfg.get('DATA_SPLIT', {}).get('test', 'val')
    sweeps = args.num_sweeps or data_cfg.get('MAX_SWEEPS', 1)
    if args.info_path:
        info_paths = [existing_path(info_root / path) if (info_root / path).is_file()
                      else existing_path(path) for path in args.info_path]
    else:
        info_key = split if args.dataset == 'once' else ('train' if split == 'train' else 'test')
        configured_split = data_cfg.get('DATA_SPLIT', {}).get(info_key, split)
        names = data_cfg.get('INFO_PATH', {}).get(info_key, [])
        if args.dataset != 'once' and split != configured_split:
            prefix = 'kitti' if args.dataset == 'kitti' else 'nuscenes'
            suffix = '' if args.dataset == 'kitti' else '_%dsweeps' % data_cfg.get('MAX_SWEEPS', 1)
            names = ['%s_infos%s_%s.pkl' % (prefix, suffix, split)]
        info_paths = [info_root / name for name in names]
        missing = [path for path in info_paths if not path.is_file()]
        if missing and not args.data_path:
            raise FileNotFoundError('Missing infos: %s; set --data_root or --info_path' % missing)
        if missing:
            logger.warning('Some infos are unavailable; unmatched raw files may have no GT: %s', missing)
        info_paths = [path for path in info_paths if path.is_file()]
    source = SceneSource(args.dataset, root, info_paths=info_paths, data_path=args.data_path,
                         ext=args.ext, split=split, version=version, max_sweeps=sweeps)
    logger.info('Dataset=%s, root=%s, split=%s, scenes=%d', args.dataset, source.root, split, len(source))
    return source


def build_demo_dataset(config, source, logger):
    from pcdet.datasets import DatasetTemplate

    class DemoDataset(DatasetTemplate):
        def __init__(self):
            super().__init__(dataset_cfg=config.DATA_CONFIG, class_names=config.CLASS_NAMES,
                             training=False, root_path=source.root, logger=logger)

        def __len__(self):
            return len(source)

        def __getitem__(self, index):
            return self.prepare_scene(source.load(index))

        def prepare_scene(self, scene):
            points = scene['points'].copy()
            points = points[np.isfinite(points).all(axis=1)]
            # Keep the full cloud for visualization; only model input uses the KITTI FOV filter.
            if source.dataset == 'kitti' and self.dataset_cfg.get('FOV_POINTS_ONLY', False):
                calib, shape = scene.get('calib'), scene.get('image_shape')
                if calib is not None and shape is not None:
                    image_points, depth = calib.lidar_to_img(points[:, :3])
                    keep = ((image_points[:, 0] >= 0) & (image_points[:, 0] < shape[1]) &
                            (image_points[:, 1] >= 0) & (image_points[:, 1] < shape[0]) & (depth >= 0))
                    points = points[keep]
                else:
                    logger.warning('No image shape/calibration for FOV filtering; using the full model input cloud')
            expected = len(self.dataset_cfg.POINT_FEATURE_ENCODING.src_feature_list)
            if points.shape[1] != expected:
                raise ValueError('Point features have %d columns, but the config expects %d' % (points.shape[1], expected))
            data = dict(points=points, frame_id=scene['frame_id'])
            if 'metadata' in scene:
                data['metadata'] = scene['metadata']
            data = self.prepare_data(data_dict=data)
            if 'voxels' in data and not len(data['voxels']):
                raise ValueError('No voxels remain in the configured point cloud range for %s' % scene['scene_id'])
            return data

    return DemoDataset()


def choose_backend(requested):
    if requested != 'auto':
        return requested
    desktop = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY') or sys.platform != 'linux')
    return 'open3d' if desktop and importlib.util.find_spec('open3d') else 'html'


def main(argv=None):
    args, config = parse_config(argv)
    logger = logging.getLogger('pcdet.demo')
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    source = build_source(args, config, logger)
    start = source.find_frame(args.frame_id) if args.frame_id else args.start_idx
    if start >= len(source):
        raise ValueError('start_idx exceeds the number of scenes')
    count = 1 if args.frame_id else args.num_samples
    end = len(source) if count == -1 else min(start + count, len(source))
    backend = choose_backend(args.backend)
    predictions = PredictionIndex(existing_path(args.predictions)) if args.predictions else None
    model, demo_dataset = None, None
    if args.ckpt:
        import torch
        from pcdet.models import build_network, load_data_to_gpu
        if not torch.cuda.is_available():
            raise RuntimeError('Checkpoint inference requires CUDA; use --predictions for saved results')
        demo_dataset = build_demo_dataset(config, source, logger)
        model = build_network(model_cfg=config.MODEL, num_class=len(config.CLASS_NAMES), dataset=demo_dataset)
        model.load_params_from_file(filename=str(existing_path(args.ckpt)), logger=logger, to_cpu=True)
        model.cuda().eval()
    else:
        logger.info('Using saved predictions' if predictions else 'No checkpoint/predictions: displaying points and available GT')
    logger.info('GT: green; predictions: red. Open3D Q/Esc closes the current frame; HTML legend toggles layers.')
    for index in range(start, end):
        scene = source.load(index)
        prediction = predictions.lookup(scene) if predictions else None
        if predictions and prediction is None:
            logger.warning('No saved predictions matched scene %s', scene['scene_id'])
        if model is not None:
            batch = demo_dataset.collate_batch([demo_dataset.prepare_scene(scene)])
            load_data_to_gpu(batch)
            with torch.no_grad():
                output, _ = model(batch)
            prediction = dict(boxes=output[0]['pred_boxes'], scores=output[0]['pred_scores'], labels=output[0]['pred_labels'])
        prediction = filter_predictions(prediction, config.CLASS_NAMES, args.score_thresh)
        points = scene['points'][np.isfinite(scene['points'][:, :3]).all(axis=1), :3]
        total_points = len(points)
        if args.max_points and len(points) > args.max_points:
            points = points[np.random.default_rng(0).choice(len(points), args.max_points, replace=False)]
        gt = box_array(scene['gt_boxes'])
        keep = valid_boxes(gt)
        gt, gt_names = gt[keep], scene['gt_names'][keep]
        if not scene['has_gt']:
            logger.info('Scene %s has no GT annotation (normal for unlabeled/test data)', scene['scene_id'])
        title = '%s | %s | points %d/%d | GT %d | predictions %d' % (
            args.dataset, scene['scene_id'], len(points), total_points, len(gt), len(prediction['boxes']))
        logger.info(title)
        if backend == 'html':
            name = re.sub(r'[^A-Za-z0-9_.-]', '_', scene['scene_id'])
            path = Path(args.output_dir) / args.dataset / (name + '.html')
            write_scene_html(path, points, gt, prediction, gt_names, title, args.point_size)
            logger.info('Saved %s', path.resolve())
        elif backend == 'open3d':
            from visual_utils.open3d_vis_utils import draw_scenes
            draw_scenes(points, gt_boxes=gt, ref_boxes=prediction['boxes'], ref_labels=prediction['labels'],
                        ref_scores=prediction['scores'], window_name=title, point_size=args.point_size)
        else:
            import mayavi.mlab as mlab
            from visual_utils.visualize_utils import draw_scenes
            draw_scenes(points, gt_boxes=gt, ref_boxes=prediction['boxes'], ref_scores=prediction['scores'])
            mlab.show(stop=True)
    logger.info('Demo done.')


if __name__ == '__main__':
    main()
