"""Open3D LiDAR scenes: green ground truth, red predictions, Z-up boxes."""
import open3d
import numpy as np
from .scene_utils import as_numpy, box_array, valid_boxes, boxes_to_corners, BOX_EDGES

box_colormap = [
    [1, .3, .2], [1, .65, 0], [0, .8, 1], [.9, .2, .8], [.6, .4, 1],
    [1, 1, 0], [.2, 1, .8], [.6, .7, 1], [1, .5, .6], [.7, .8, .2],
]


def get_coor_colors(obj_labels):
    labels = as_numpy(obj_labels).astype(int)
    return np.asarray(box_colormap)[labels % len(box_colormap)]


def translate_boxes_to_open3d_instance(gt_boxes):
    box = np.asarray(gt_boxes)[:7]
    corners = boxes_to_corners(box[None])[0]
    line_set = open3d.geometry.LineSet(
        points=open3d.utility.Vector3dVector(corners),
        lines=open3d.utility.Vector2iVector(BOX_EDGES))
    rotation = open3d.geometry.get_rotation_matrix_from_axis_angle(np.array([0., 0., box[6]]))
    return line_set, open3d.geometry.OrientedBoundingBox(box[:3], rotation, box[3:6])


def build_scene_geometries(points, gt_boxes=None, ref_boxes=None, point_colors=None, draw_origin=True):
    points = as_numpy(points)
    finite = np.isfinite(points[:, :3]).all(axis=1)
    cloud = open3d.geometry.PointCloud()
    cloud.points = open3d.utility.Vector3dVector(points[finite, :3])
    if point_colors is None:
        cloud.paint_uniform_color([.65, .72, .8])
    else:
        cloud.colors = open3d.utility.Vector3dVector(as_numpy(point_colors)[finite])
    geometries = [cloud]
    if draw_origin:
        geometries.append(open3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0))
    for values, color in [(gt_boxes, (0.1, 1., .3)), (ref_boxes, (1., .25, .1))]:
        boxes = box_array(values)
        for box in boxes[valid_boxes(boxes)]:
            lines, _ = translate_boxes_to_open3d_instance(box)
            lines.paint_uniform_color(color)
            geometries.append(lines)
    return geometries


def draw_scenes(points, gt_boxes=None, ref_boxes=None, ref_labels=None, ref_scores=None,
                point_colors=None, draw_origin=True, window_name='LiDAR | GT: green | Prediction: red',
                point_size=1.5):
    geometries = build_scene_geometries(points, gt_boxes, ref_boxes, point_colors, draw_origin)
    vis = open3d.visualization.Visualizer()
    if not vis.create_window(window_name=window_name, width=1280, height=800):
        raise RuntimeError('Open3D could not create a window; use --backend html')
    try:
        for geometry in geometries:
            vis.add_geometry(geometry)
        options = vis.get_render_option()
        options.point_size = point_size
        options.background_color = np.array([.04, .05, .07])
        options.line_width = 2.0
        view = vis.get_view_control()
        view.set_front([-.6, -.6, .6])
        view.set_up([0, 0, 1])
        vis.run()
    finally:
        vis.destroy_window()


def draw_box(vis, gt_boxes, color=(0, 1, 0), ref_labels=None, score=None):
    boxes = box_array(gt_boxes)
    labels = None if ref_labels is None else as_numpy(ref_labels).astype(int)
    for i in np.flatnonzero(valid_boxes(boxes)):
        lines, _ = translate_boxes_to_open3d_instance(boxes[i])
        lines.paint_uniform_color(color if labels is None else box_colormap[(labels[i] - 1) % len(box_colormap)])
        vis.add_geometry(lines)
    return vis
