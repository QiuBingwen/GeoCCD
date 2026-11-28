"""Common geometry and a display-independent HTML renderer."""

from pathlib import Path
import numpy as np


BOX_EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6],
                      [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7], [0, 5], [1, 4]])


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def box_array(value):
    if value is None:
        return np.empty((0, 7), dtype=np.float32)
    boxes = as_numpy(value)
    if boxes.ndim == 3 and boxes.shape[0] == 1:
        boxes = boxes[0]
    if not boxes.size:
        return np.empty((0, 7), dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] < 7:
        raise ValueError('Boxes must have shape [N, 7+] or [1, N, 7+]')
    return boxes[:, :7].astype(np.float32, copy=True)


def valid_boxes(boxes):
    return np.isfinite(boxes).all(axis=1) & (boxes[:, 3:6] > 0).all(axis=1)


def filter_predictions(prediction, class_names, threshold):
    if prediction is None:
        return dict(boxes=np.empty((0, 7)), scores=np.empty(0), labels=np.empty(0, dtype=int),
                    names=np.empty(0, dtype=str))
    boxes = box_array(prediction['boxes'])
    count = len(boxes)
    scores = np.ones(count) if prediction.get('scores') is None else as_numpy(prediction['scores']).reshape(-1)
    labels = np.zeros(count, dtype=int) if prediction.get('labels') is None else as_numpy(prediction['labels']).astype(int).reshape(-1)
    names = prediction.get('names')
    if names is None:
        names = np.asarray([class_names[i - 1] if 1 <= i <= len(class_names) else str(i) for i in labels])
    else:
        names = np.asarray(names).reshape(-1)
    if any(len(values) != count for values in (scores, labels, names)):
        raise ValueError('Prediction boxes, scores, labels and names must have equal lengths')
    keep = valid_boxes(boxes) & np.isfinite(scores) & (scores >= threshold)
    return dict(boxes=boxes[keep], scores=scores[keep], labels=labels[keep], names=names[keep])


def boxes_to_corners(boxes):
    boxes = box_array(boxes)
    template = np.array([[1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1],
                         [1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1]]) / 2
    corners = boxes[:, None, 3:6] * template[None]
    x, y = corners[:, :, 0].copy(), corners[:, :, 1].copy()
    cosine, sine = np.cos(boxes[:, 6, None]), np.sin(boxes[:, 6, None])
    corners[:, :, 0] = x * cosine - y * sine
    corners[:, :, 1] = x * sine + y * cosine
    return corners + boxes[:, None, :3]


def write_scene_html(path, points, gt_boxes, predictions, gt_names=(), title='LiDAR scene', point_size=1.5):
    import plotly.graph_objects as go

    points = as_numpy(points)
    figure = go.Figure(go.Scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2], mode='markers', name='Scene points',
        marker=dict(size=point_size, color='#a5b4c4', opacity=0.8), hoverinfo='skip'))
    for name, boxes, names, scores, color in [
        ('GT', gt_boxes, gt_names, None, '#22dd66'),
        ('Prediction', predictions['boxes'], predictions['names'], predictions['scores'], '#ff5533'),
    ]:
        coordinates, descriptions = [], []
        for i, corners in enumerate(boxes_to_corners(boxes)):
            label = str(names[i]) if len(names) > i else name
            if scores is not None:
                label += ' %.3f' % scores[i]
            for a, b in BOX_EDGES:
                coordinates.extend((corners[a], corners[b], [np.nan] * 3))
                descriptions.extend([label] * 3)
        coordinates = np.asarray(coordinates).reshape(-1, 3)
        figure.add_trace(go.Scatter3d(
            x=coordinates[:, 0], y=coordinates[:, 1], z=coordinates[:, 2], mode='lines',
            name='%s (%d)' % (name, len(boxes)), line=dict(color=color, width=4),
            text=descriptions, hoverinfo='text'))
    figure.update_layout(title=title, template='plotly_dark',
                         scene=dict(aspectmode='data', xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)',
                                    camera=dict(eye=dict(x=-1.5, y=-1.5, z=1))),
                         margin=dict(l=0, r=0, b=0, t=45), legend=dict(itemsizing='constant'))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(str(path), include_plotlyjs=True, auto_open=False)
    return figure
