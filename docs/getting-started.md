# Getting Started with UATP

The public UATP implementation includes the MapTR dual-head model, its training configuration, map export, and an adaptor for nuScenes trajectories. MapUncertaintyPrediction provides the base data preparation and mapping tools.

## Environment Setup

From the UATP repository, prepare the MapTR source and set `DATA_ROOT` to the directory for nuScenes and the generated files.

```bash
export UATP_ROOT="$PWD"
export BASE_ROOT="$PWD/MapUncertaintyPrediction"
export MAPTR_ROOT="$PWD/maptr-workspace"
export DATA_ROOT="$PWD/data"

git clone https://github.com/alfredgu001324/MapUncertaintyPrediction.git "$BASE_ROOT"
git -C "$BASE_ROOT" checkout --detach 0a11ee4b925e4967f2f889079d4086b663d396dc
python maptr/prepare.py "$BASE_ROOT" "$MAPTR_ROOT"
```

| Stage | Setup |
| :--- | :--- |
| Mapping | Use the upstream Linux/CUDA environment with Python 3.8, PyTorch 1.9.1 with CUDA 11.1, and MMCV 1.4.0. The build steps cover MMDetection3D and the geometric kernel attention operator. [Mapping setup](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/env.md#map-estimation-environment-setup) |
| Adaptor and forecasting | Use the prediction environment with `trajdata==1.3.1` and its nuScenes dependencies. Install the corresponding HiVT or DenseTNT dependencies for the predictor being used. [Prediction setup](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/env.md#trajectory-prediction-environment-setup) |

Build MMDetection3D and Geometric Kernel Attention in `$MAPTR_ROOT/mmdetection3d` and `$MAPTR_ROOT/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn` using the mapping setup above.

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

Set `UATP_MAPTR_BACKBONE` to a ResNet-50 initialization checkpoint, `GPUS` to the number of GPUs, and `WORK_DIR` to an output directory. [Upstream pretrained weights](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/prepare_dataset.md)

```bash
cd "$MAPTR_ROOT"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
MAPTR_CFG=projects/configs/maptr/maptr_uatp.py
bash tools/dist_train.sh "$MAPTR_CFG" "$GPUS" --work-dir "$WORK_DIR" --no-validate
```

Set `CHECKPOINT` to a checkpoint from that run. Export each split with its own annotation file.

```bash
mkdir -p "$DATA_ROOT/adaptor_files/maptr"
for split in train val; do
  python tools/test.py "$MAPTR_CFG" "$CHECKPOINT" \
    --cfg-options "data.test.ann_file=$DATA_ROOT/processed/maptr/nuscenes_infos_temporal_${split}.pkl" \
    --out "$DATA_ROOT/adaptor_files/maptr/mapping_results_maptr_${split}.pickle"
done

python tools/test.py "$MAPTR_CFG" "$CHECKPOINT" --eval chamfer
```

The MapTR exporter writes points, class labels, nuScenes sample tokens, positional scales in meters (`betas_3d`), selected-class probabilities from both heads (`scores_3d`, `scores_3d1`), and class-wise logits (`all_scores`, `all_scores1`) under `pts_bbox`.

## Merge Maps and Trajectories

Use split-matched frame indices and ground-truth map metadata with each prediction export. The upstream adaptor guide links the index and annotation artifacts. [Adapter input files](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/adaptor.md#necessary-files)

The adaptor joins trajectories and maps by nuScenes sample token. It stores the predictions and uncertainty fields in `predicted_map` and optional ground-truth map metadata under `maptr_gt_map`.

```bash
for split in train val; do
  python "$UATP_ROOT/adaptor/uatp_adaptor.py" \
    --version trainval --split "$split" \
    --dataroot "$DATA_ROOT/nuscenes" \
    --index_file "$DATA_ROOT/adaptor_files/traj_scene_frame_full_${split}.pkl" \
    --map_file "$DATA_ROOT/adaptor_files/maptr/mapping_results_maptr_${split}.pickle" \
    --gt_map_file "$DATA_ROOT/adaptor_files/gt_full_${split}.pickle" \
    --save_path "$DATA_ROOT/trj_data/maptr"
done
```

To use trajectories you have already prepared, pass `--trajectory_root` in place of `--dataroot` and `--index_file`.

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
| `predicted_map[k + '_scores_all']` | `[N, C]` | Mean logits across map classes |
| `predicted_map[k + '_scores_deta_all']` | `[N, C]` | Semantic disagreement across map classes |

The released MapTR adaptor uses the class order `divider`, `ped_crossing`, `boundary`.

## Train and Evaluate the Trajectory Predictor

A predictor can read the merged split directories using the scene schema above. The upstream repository provides setup and entry points for the HiVT and DenseTNT backbones. [Upstream forecasting guide](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/trj.md)

## Visualize the Results

Point the map and trajectory viewer at the split's `data/` directory. This example displays the adapted validation samples.

```bash
python "$BASE_ROOT/adaptor/adaptor_vis.py" --data_path "$DATA_ROOT/trj_data/maptr/val/data"
```

For forecast overlays, use `vis_std.py` with adapted samples, exported forecast results, and the visualization metadata. [Forecast visualization](https://github.com/alfredgu001324/MapUncertaintyPrediction/blob/0a11ee4b925e4967f2f889079d4086b663d396dc/docs/visualization.md)
