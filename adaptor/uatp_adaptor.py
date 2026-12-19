"""Join probabilistic map predictions and nuScenes trajectories by sample token."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

def normalize_lanes(x, y, lanes, theta):
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])

    n_lanes = []
    for lane in lanes:
        normalize_lane = np.dot(lane[:, :2] - np.array([x, y]), R)
        n_lanes.append(normalize_lane)

    return n_lanes

def denormalize_lanes(x, y, lanes, theta):
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])

    n_lanes = []
    for lane in lanes:
        normalize_lane = np.dot(lane[:, :2], R.T) + np.array([x, y])
        n_lanes.append(normalize_lane)

    return n_lanes

def lanes_within_bound(lanes, width, height):
    qualified_lanes = []
    for lane in lanes:
        x_conditions = (lane[:, 0] > -width / 2) & (lane[:, 0] < width / 2)
        y_conditions = (lane[:, 1] > -height / 2) & (lane[:, 1] < height / 2)
        to_append = lane[x_conditions & y_conditions]
        if len(to_append) > 1:
            qualified_lanes.append(to_append)

    return qualified_lanes

def get_vec_map(map_api, map_name, scene_cache, mean_pt, heading):
    vec_map = map_api.get_map(f"{map_name}", scene_cache=scene_cache,
                              incl_road_lanes=True,
                              incl_road_areas=True,
                              incl_ped_crosswalks=True,
                              incl_ped_walkways=True)

    width = 60
    height = 30
    radius = np.sqrt((width / 2) ** 2 + (height / 2) ** 2)

    lanes = vec_map.get_lanes_within(mean_pt, radius)
    centerlines = [lane.center.points for lane in lanes]
    left_boundary = [lane.left_edge.interpolate(num_pts=100).points for lane in lanes if lane.left_edge is not None]
    right_boundary = [lane.right_edge.interpolate(num_pts=100).points for lane in lanes if lane.right_edge is not None]

    n_centerlines = normalize_lanes(mean_pt[0], mean_pt[1], centerlines, heading)
    bounded_centerlines = lanes_within_bound(n_centerlines, width, height)
    world_bounded_centerlines = denormalize_lanes(mean_pt[0], mean_pt[1], bounded_centerlines, heading)

    n_left_edge = normalize_lanes(mean_pt[0], mean_pt[1], left_boundary, heading)
    bounded_left_edge = lanes_within_bound(n_left_edge, width, height)
    world_bounded_left_edge = denormalize_lanes(mean_pt[0], mean_pt[1], bounded_left_edge, heading)

    n_right_edge = normalize_lanes(mean_pt[0], mean_pt[1], right_boundary, heading)
    bounded_right_edge = lanes_within_bound(n_right_edge, width, height)
    world_bounded_right_edge = denormalize_lanes(mean_pt[0], mean_pt[1], bounded_right_edge, heading)

    return {
        "centerlines": world_bounded_centerlines,
        "left_edges": world_bounded_left_edge,
        "right_edges": world_bounded_right_edge
    }

def collect_trajectories(args):
    from torch.utils.data import DataLoader
    from trajdata import MapAPI, UnifiedDataset
    dataset = UnifiedDataset(
        desired_data=[f"nusc_{args.version}-{args.split}"],
        centric="scene",
        desired_dt=0.1,
        incl_robot_future=True,
        incl_raster_map=True,

        standardize_data=False,
        raster_map_params={
            "px_per_m": 2,
            "map_size_px": 224,
            "offset_frac_xy": (-0.5, 0.0),
        },
        num_workers=4,
        verbose=True,
        data_dirs={
            f"nusc_{args.version}": args.dataroot,
        },
    )

    print(f"# Data Samples: {len(dataset):,}")

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=dataset.get_collate_fn(),
        num_workers=4,
    )

    cache_path = Path("~/.unified_data_cache").expanduser()
    map_api = MapAPI(cache_path)

    scene_cache = None

    data = {}
    scene_frame_count = {}

    file_name = args.index_file
    with open(file_name, 'rb') as file:
        scene_data = pickle.load(file)

    scenario_count = 0
    for batch in tqdm(dataloader):
        ego_hist_len = batch.agent_hist_len[:, 0]
        ego_fut_len = batch.agent_fut_len[:, 0]

        scene_frame_count[batch.scene_ids[0]] = len(scene_data[batch.scene_ids[0]])
        values = [(value - 1) for value in scene_frame_count.values()]
        cumulative_sums = [cumsum * 5 + i for i, cumsum in enumerate(np.cumsum(values))]

        if ego_hist_len < 20 or ego_fut_len < 30:
            continue

        else:
            idx = batch.data_idx
            dt = batch.dt

            cum_index = np.searchsorted(cumulative_sums, idx)
            scene_name = list(scene_frame_count.keys())[cum_index.item()]
            if cum_index == 0:
                frame_idx = idx / 5
            else:
                frame_idx = (idx - cumulative_sums[cum_index.item() - 1] - 1) / 5

            if frame_idx.item().is_integer():
                pass
            else:
                continue

            sample_token = scene_data[scene_name][frame_idx.item()]

            agent_hist = batch.agent_hist.squeeze(0)[1:, -20:,
                         [0, 1, 3, 4, 7]]
            agent_fut = batch.agent_fut.squeeze(0)[1:, :30, :2]
            agent_type = batch.agent_type[:, 1:].ravel()

            valid_hist = np.where(~np.any(np.isnan(agent_hist.numpy()), axis=(1, 2)))[0]
            valid_fut = np.where(~np.any(np.isnan(agent_fut.numpy()), axis=(1, 2)))[0]
            valid_agent_idx = np.intersect1d(valid_hist.ravel(), valid_fut.ravel())

            agent_hist = agent_hist[valid_agent_idx]
            agent_fut = agent_fut[valid_agent_idx]
            agent_type = agent_type[valid_agent_idx]

            ego_type = batch.agent_type[:, 0]
            ego_pos = batch.centered_agent_state.position
            ego_heading = batch.centered_agent_state.heading

            ego_hist = batch.agent_hist.squeeze(0)[0, -20:, :2]
            ego_fut = batch.agent_fut.squeeze(0)[0, :30, :2]

            map_name = batch.map_names[0]
            vec_map = get_vec_map(map_api, map_name, scene_cache,
                                  torch.cat((ego_pos, torch.tensor([[0]])), dim=1).squeeze(0).numpy(),
                                  ego_heading.item())

            data[scenario_count] = {
                'dt': dt.numpy(),
                'agent_type': agent_type.numpy(),
                'agent_hist': agent_hist.numpy(),
                'agent_fut': agent_fut.numpy(),
                'ego_type': ego_type.numpy(),
                'ego_pos': ego_pos.numpy(),
                'ego_heading': ego_heading.numpy(),
                'ego_hist': ego_hist.numpy(),
                'ego_fut': ego_fut.numpy(),
                'map_name': map_name,
                'gt_map': vec_map,
                'scene_name': scene_name,
                'sample_token': sample_token,
            }
            scenario_count += 1

    return data.values()

MAPTR_CLASSES = ('divider', 'ped_crossing', 'boundary')

def numpy_array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)

def world_lanes(points, ego_pos, ego_heading):
    points = points[..., [1, 0]].copy()
    points[..., 1] *= -1
    return denormalize_lanes(*ego_pos, points, ego_heading)

def map_fields(prediction, ego_pos, ego_heading):
    pts_bbox = prediction['pts_bbox']
    points = numpy_array(pts_bbox['pts_3d'])
    betas = numpy_array(pts_bbox['betas_3d'])
    labels = numpy_array(pts_bbox['labels_3d'])
    score_a = numpy_array(pts_bbox['scores_3d'])
    score_b = numpy_array(pts_bbox['scores_3d1'])
    all_a = numpy_array(pts_bbox['all_scores'])
    all_b = numpy_array(pts_bbox['all_scores1'])

    count = len(labels)
    if (
        points.ndim != 3 or points.shape[0] != count or points.shape[-1] != 2
        or betas.shape != points.shape
        or score_a.shape != (count,) or score_b.shape != (count,)
        or all_a.shape != (count, len(MAPTR_CLASSES)) or all_b.shape != all_a.shape
        or np.any((labels < 0) | (labels >= len(MAPTR_CLASSES)))
    ):
        raise ValueError('Inconsistent UATP MapTR export fields.')

    score_mean = (score_a + score_b) / 2
    score_deta = np.maximum((score_a - score_b) ** 2, 1e-6)
    all_mean = (all_a + all_b) / 2
    all_deta = np.maximum((all_a - all_b) ** 2, 1e-6)
    merged = {}
    for label, category in enumerate(MAPTR_CLASSES):
        keep = labels == label
        merged[category] = world_lanes(points[keep], ego_pos, ego_heading)
        merged[f'{category}_betas'] = betas[keep]
        merged[f'{category}_scores'] = score_mean[keep]
        merged[f'{category}_scores_deta'] = score_deta[keep]
        merged[f'{category}_scores_all'] = all_mean[keep]
        merged[f'{category}_scores_deta_all'] = all_deta[keep]
    return merged

def load_pickle(path):
    with Path(path).open('rb') as handle:
        return pickle.load(handle)

def prediction_index(path):
    records = load_pickle(path)
    if isinstance(records, dict):
        records = records['bbox_results']
    results = {}
    for record in records:
        token = record['pts_bbox']['sample_idx']
        if token in results:
            raise ValueError(f'Duplicate nuScenes sample token {token} in {path}.')
        results[token] = record
    return results

def attach_predictions(samples, predictions, ground_truth=None):
    ground_truth = ground_truth or {}
    for sample in samples:
        token = sample['sample_token']
        if token not in predictions:
            continue
        ego_pos = np.asarray(sample['ego_pos']).reshape(-1, 2)[0]
        ego_heading = np.asarray(sample['ego_heading']).item()
        sample['predicted_map'] = map_fields(predictions[token], ego_pos, ego_heading)
        if token in ground_truth:
            labels = numpy_array(ground_truth[token]['gt_labels'])
            lines = numpy_array(ground_truth[token]['gt_lines'])
            sample['maptr_gt_map'] = {
                category: world_lanes(lines[labels == label], ego_pos, ego_heading)
                for label, category in enumerate(MAPTR_CLASSES)
            }
        yield sample

def run(args):
    directory = Path(args.save_path) / args.split / 'data'
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f'Choose an empty output directory. Found existing files in {directory}.')
    if args.trajectory_root:
        trajectory_dir = Path(args.trajectory_root) / args.split / 'data'
        paths = sorted(trajectory_dir.glob('scene-*.pkl'))
        if not paths:
            raise ValueError(f'No input trajectories found in {trajectory_dir}.')
        samples = (load_pickle(path) for path in paths)
    else:
        samples = collect_trajectories(args)
    predictions = prediction_index(args.map_file)
    ground_truth = load_pickle(args.gt_map_file) if args.gt_map_file else None
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    for count, sample in enumerate(
        attach_predictions(samples, predictions, ground_truth), start=1
    ):
        with (directory / f'scene-{count - 1}.pkl').open('xb') as handle:
            pickle.dump(sample, handle, protocol=pickle.HIGHEST_PROTOCOL)
    if not count:
        raise ValueError('No sample tokens matched. Check the dataset and export splits.')
    print(f'Wrote {count} matched samples to {directory}')

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='trainval', choices=('trainval', 'mini'))
    parser.add_argument('--split', default='val', choices=('train', 'train_val', 'val', 'mini_train', 'mini_val'))
    parser.add_argument('--dataroot', help='nuScenes raw dataset directory')
    parser.add_argument('--index_file', help='nuScenes scene-to-sample index pickle')
    parser.add_argument('--trajectory_root', help='reuse existing <split>/data/scene-*.pkl trajectories')
    parser.add_argument('--map_file', required=True, help='raw map prediction pickle for this split')
    parser.add_argument('--gt_map_file', help='optional MapTR ground-truth map pickle')
    parser.add_argument('--save_path', required=True, help='output trajectory dataset root')
    args = parser.parse_args()
    if not args.trajectory_root and not (args.dataroot and args.index_file):
        parser.error('Provide either --trajectory_root or both --dataroot and --index_file.')
    return args

if __name__ == '__main__':
    run(parse_args())
