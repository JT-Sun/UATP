# Getting Started with UATP

UATP uses the public MapUncertaintyPrediction tools for nuScenes preparation and backbone setup. The UATP map heads produce paired predictions, and the UATP adaptor adds positional and semantic uncertainty to the trajectory samples. The UATP commands require the corresponding research code, configurations, and checkpoints, which are pending public release.

## Environment Setup

Use the following upstream revision for the base tools and configurations. Set `DATA_ROOT` to the directory that will hold nuScenes and the generated files.

```bash
git clone https://github.com/alfredgu001324/MapUncertaintyPrediction.git
git -C MapUncertaintyPrediction checkout --detach 0a11ee4b925e4967f2f889079d4086b663d396dc
export BASE_ROOT="$PWD/MapUncertaintyPrediction"
export DATA_ROOT="$PWD/data"
```

| Stage | Setup |
| :--- | :--- |
| Mapping | Use the upstream Linux/CUDA environment with Python 3.8, PyTorch 1.9.1 with CUDA 11.1, and MMCV 1.4.0. The build steps cover MMDetection3D and the geometric kernel attention operator. [Mapping setup](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/env.md#map-estimation-environment-setup) |
| Adaptor and forecasting | Use the prediction environment with `trajdata==1.3.1` and its nuScenes dependencies. Install the corresponding HiVT or DenseTNT dependencies for the predictor being used. [Prediction setup](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/env.md#trajectory-prediction-environment-setup) |

Under `BASE_ROOT/MapTRv2_modified/`, the mapping build directories are `mmdetection3d/` and `projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn/`.

## Prepare the Dataset

Download nuScenes v1.0 and the CAN bus expansion. Extract them together under `DATA_ROOT/nuscenes`. The full MapTR and MapTRv2 conversion commands below read the trainval and test releases. [nuScenes downloads](https://www.nuscenes.org/download)

```text
data/
├── nuscenes/
│   ├── can_bus/
│   ├── maps/
│   ├── samples/
│   ├── sweeps/
│   ├── v1.0-trainval/
│   ├── v1.0-test/
│   └── v1.0-mini/    # optional
├── processed/
│   ├── maptr/         # nuscenes_infos_temporal_{train,val}.pkl
│   ├── maptrv2/       # nuscenes_map_infos_temporal_{train,val}.pkl
│   ├── stream/       # nuscenes_map_infos_{train,val}.pkl
│   └── stream_new/   # nuscenes_map_infos_{train,val}_newsplit.pkl
├── adaptor_files/
│   ├── traj_scene_frame_full_{train,val}.pkl
│   ├── gt_full_{train,val}.pickle
│   └── maptr/
│       └── mapping_results_maptr_{train,val}.pickle
└── trj_data/
    ├── maptr/
    │   ├── train/data/scene-*.pkl
    │   └── val/data/scene-*.pkl
    ├── maptrv2/
    ├── maptrv2_cent/
    └── stream/
```

Generate the annotation caches in the mapping environment. MapTRv2 and MapTRv2-Centerline share the MapTRv2 cache. The StreamMapNet configuration uses the new-split training cache and the standard validation cache.

```bash
mkdir -p "$DATA_ROOT"/processed/{maptr,maptrv2,stream,stream_new}

(
  cd "$BASE_ROOT/MapTR_modified" || exit 1
  python tools/create_data.py nuscenes \
    --root-path "$DATA_ROOT/nuscenes" --canbus "$DATA_ROOT/nuscenes" \
    --out-dir "$DATA_ROOT/processed/maptr" --extra-tag nuscenes --version v1.0
)

(
  cd "$BASE_ROOT/MapTRv2_modified" || exit 1
  python tools/maptrv2/custom_nusc_map_converter.py \
    --root-path "$DATA_ROOT/nuscenes" --canbus "$DATA_ROOT/nuscenes" \
    --out-dir "$DATA_ROOT/processed/maptrv2" --extra-tag nuscenes --version v1.0
)

(
  cd "$BASE_ROOT/StreamMapNet_modified" || exit 1
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  python tools/data_converter/nuscenes_converter.py \
    --data-root "$DATA_ROOT/nuscenes" --dest_path "$DATA_ROOT/processed/stream_new" --newsplit
  python tools/data_converter/nuscenes_converter.py \
    --data-root "$DATA_ROOT/nuscenes" --dest_path "$DATA_ROOT/processed/stream"
)
```

## Train and Evaluate the Mapper

The upstream repository provides public training and evaluation commands for the mapping backbones. [Upstream mapping guide](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/map.md)

For a UATP MapTR run, point `data_root` to the raw dataset and the annotation paths to the corresponding caches. Set the backbone initialization path for the selected model. [Upstream data and initialization guide](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/prepare_dataset.md)

From the UATP MapTR component, set `MAPTR_CFG` to the mapper configuration, `GPUS` to the number of training GPUs, and `WORK_DIR` to the run's output directory.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
bash tools/dist_train.sh "$MAPTR_CFG" "$GPUS" --work-dir "$WORK_DIR" --no-validate
```

Set `CHECKPOINT` to the trained checkpoint that matches `MAPTR_CFG`. Export each split with its own annotation file.

```bash
mkdir -p "$DATA_ROOT/adaptor_files/maptr"
for split in train val; do
  python tools/test.py "$MAPTR_CFG" "$CHECKPOINT" \
    --cfg-options "data.test.ann_file=$DATA_ROOT/processed/maptr/nuscenes_infos_temporal_${split}.pkl" \
    --out "$DATA_ROOT/adaptor_files/maptr/mapping_results_maptr_${split}.pickle"
done

python tools/test.py "$MAPTR_CFG" "$CHECKPOINT" \
  --cfg-options "data.test.ann_file=$DATA_ROOT/processed/maptr/nuscenes_infos_temporal_val.pkl" \
  --eval chamfer
```

The UATP MapTR exporter stores points, class labels, sample IDs, position uncertainty (`betas_3d`), and the two heads' semantic scores (`scores_3d`, `scores_3d1`, `all_scores`, `all_scores1`) under `pts_bbox`.

## Merge Maps and Trajectories

Use split-matched frame indices and ground-truth map metadata with each prediction export. The upstream adaptor guide links the index and annotation artifacts. [Adapter input files](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/adaptor.md#necessary-files)

Set `UATP_ADAPTOR` to the adaptor entry point in the corresponding UATP checkout. It joins the trajectory and prediction records by nuScenes sample identifier. The mapper's outputs and uncertainties are stored in `predicted_map`. The ground-truth map metadata is stored under `maptr_gt_map`.

```bash
for split in train val; do
  python "$UATP_ADAPTOR" \
    --version trainval --split "$split" --map_model MapTR \
    --dataroot "$DATA_ROOT/nuscenes" \
    --index_file "$DATA_ROOT/adaptor_files/traj_scene_frame_full_${split}.pkl" \
    --map_file "$DATA_ROOT/adaptor_files/maptr/mapping_results_maptr_${split}.pickle" \
    --gt_map_file "$DATA_ROOT/adaptor_files/gt_full_${split}.pickle" \
    --save_path "$DATA_ROOT/trj_data/maptr"
done
```

For a MapTRv2-Centerline export, pass `--centerline`, use the matching MapTRv2 exports, and save under `trj_data/maptrv2_cent/`.

### UATP Scene File Schema

Each `scene-*.pkl` contains one trajectory sample. `N` is the number of map elements of a given type, `P` is the number of sampled points in each polyline, and `C` is the number of map classes. In the verified MapTR train and val samples, `P = 20` and `C = 3`.

| Field | Shape | Meaning |
| :--- | :--- | :--- |
| `scene_name`, `sample_token` | Identifiers | Source scene and matched nuScenes sample |
| `agent_hist` | `[agents, 20, 5]` | Agent history with x, y, x velocity, y velocity, and heading |
| `agent_fut` | `[agents, 30, 2]` | Future x and y coordinates |
| `ego_hist`, `ego_fut` | `[20, 2]`, `[30, 2]` | Ego history and future coordinates |
| `predicted_map[k]` | `[N, P, 2]` | A list of `N` polylines, each stored as a `[P, 2]` array |
| `predicted_map[k + '_betas']` | `[N, P, 2]` | Two positional uncertainty channels per point |
| `predicted_map[k + '_scores']` | `[N]` | Mean confidence for the selected class |
| `predicted_map[k + '_scores_deta']` | `[N]` | Semantic disagreement for the selected class |
| `predicted_map[k + '_scores_all']` | `[N, C]` | Mean scores across map classes |
| `predicted_map[k + '_scores_deta_all']` | `[N, C]` | Semantic disagreement across map classes |

The map types are `divider`, `ped_crossing`, and `boundary`, with `centerline` available in the centerline variant. The UATP HiVT loader can append the two positional uncertainty channels to the two coordinates, giving four values per lane point.

## Train and Evaluate the Trajectory Predictor

From the UATP HiVT component, set `HIVT_CHECKPOINT` to the trained `.ckpt` file. `--root` points to the directory containing the `train/` and `val/` splits for one mapper. Use `--centerline` with the centerline data in both commands.

```bash
python train.py --root "$DATA_ROOT/trj_data/maptr" --method unc --embed_dim 128
python eval.py --root "$DATA_ROOT/trj_data/maptr" --split val \
  --method unc --ckpt_path "$HIVT_CHECKPOINT"
```

DenseTNT consumes the split directories directly. For the matching UATP DenseTNT implementation, use the upstream nuScenes runner as a starting point. Set `--data_dir` to `trj_data/<mapper>/train/data/` and `--data_dir_for_val` to `trj_data/<mapper>/val/data/`. [DenseTNT runner options](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/DenseTNT_modified/train_and_eval.sh)

## Visualize the Results

Point the map and trajectory viewer at the split's `data/` directory. This example displays the adapted validation samples.

```bash
python "$BASE_ROOT/adaptor/adaptor_vis.py" --data_path "$DATA_ROOT/trj_data/maptr/val/data"
```

For forecast overlays, use `vis_std.py` with adapted samples, exported forecast results, and the visualization metadata. [Forecast visualization](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/visualization.md)
