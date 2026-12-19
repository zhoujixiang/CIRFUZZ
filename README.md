# CIRFUZZ

<img width="750" height="250" alt="image" src="https://github.com/user-attachments/assets/65f0e59f-e393-4e59-b69c-b57594f9e605" />

CIRFUZZ is a fuzzer for collaborative 3D object detection. We use it to find
*collaboration-induced regressions* (CIRs). 

## Installation

Test case generation requires Python 3.7 or later and the following packages.

```bash
python -m pip install numpy pyyaml open3d matplotlib
```

To run the perception models, set up the `v2v4real` environment with PyTorch and
the [V2V4Real dependencies](V2V4Real/requirements.txt). Use the copy of
[V2V4Real](V2V4Real/) in this repository. We added `--compare_ego_v2x` to
[the inference script](V2V4Real/opencood/tools/inference.py) to evaluate each
scene with and without collaboration.

## Data preparation

Download the [V2V4Real test set](https://github.com/ucla-mobility/V2V4Real#data-download)
in OPV2V format. Set `--dataset-dir` to the directory containing the test
scenarios. By default, agent `0` is the ego vehicle and agent `1` is the collaborator.

We use FRNet to extract road points. To generate the labels, set the dataset
paths for [road_prediction](road_prediction/) and run the following command
from the repository root.

```bash
(cd road_prediction && python dataset_init.py)
```

The script writes per-point labels to `predictions/*.label`. You can inspect
them with [frnet_visualize_road.py](road_prediction/tools/frnet_visualize_road.py).
If no labels are available, the fuzzer estimates the road surface from ground points.

For vehicle insertion, download a car mesh from [ShapeNet](https://huggingface.co/ShapeNet)
and specify its location with `--mesh-path`. You can skip this step for deletion.

### Pretrained models

Download the [model checkpoints](https://figshare.com/s/f894a46df20fd29e8cdb)
and place each checkpoint (`*epoch*.pth`) in the same directory as its
corresponding `config.yaml`. Pass this directory to `--model-dir`.

Some configuration files contain absolute paths. Check
[CIRFUZZING/config/dataset_config.yml](CIRFUZZING/config/dataset_config.yml)
and the `root_dir` and `validate_dir` entries in the relevant
[model configuration](V2V4Real/opencood/hypes_yaml/) before running the experiments.

## Usage

### Generate a test case

Start with vehicle deletion on a single frame. This example requires neither
a mesh nor a model checkpoint. The script still expects a model directory.

```bash
cd CIRFUZZING
DATA_DIR=/path/to/v2v4real/test
MODEL_DIR=/path/to/early_fusion_model

python cps_fuzz.py \
    --dataset-dir "$DATA_DIR" \
    --model-dir "$MODEL_DIR" \
    --iterations 1 \
    --process random \
    --operations delete \
    --candidates-per-step 1 \
    --fill-delete-shadow \
    --output-dir ./fuzz_out/demo
```

If the sampled frame has no vehicle in the selected region, try another frame
with `--frames scenario/frame`. For a successful deletion, compare the original
scene in `fuzz_out/demo/baseline_cases/` with the modified scene in
`fuzz_out/demo/valid_cases/`. The fuzzer removes the vehicle from the point
cloud and its YAML annotation. With `--fill-delete-shadow`, it also samples
road points to fill the area previously occluded by the vehicle.

### Run CIRFUZZ

The following example uses an early fusion model. Run it from the same
`CIRFUZZING` directory with the paths set above.

```bash
conda activate v2v4real
MESH_PATH=/path/to/car.obj

python cps_fuzz.py \
    --dataset-dir "$DATA_DIR" \
    --model-dir "$MODEL_DIR" \
    --mesh-path "$MESH_PATH" \
    --run-inference \
    --fusion-method early \
    --process fuzz \
    --operations both \
    --mutation-region coop_only_outside \
    --iterations 10 \
    --ops-per-case 3 \
    --candidates-per-step 5 \
    --seed 0 \
    --output-dir ./fuzz_out/early
```

For each of the 10 sampled frames, CIRFUZZ performs three mutation steps.
At each step, it generates up to five candidates and selects the one with the
highest fitness for the next step. With `--process random`, the fuzzer picks
the next candidate at random. Use `--process both` to run both strategies on
the same frames.

The default region is `coop_only_outside`. Use `--mutation-region overlap`
to test the area covered by both LiDARs, or `--mutation-region ego_only` to
modify only the ego vehicle's data outside the collaborator's range.
Run `python cps_fuzz.py --help` for the full list of options.

### Inspect the results

In the example above, `fuzz_out/early/fuzz_manifest.yaml` records the mutations
and fitness scores for each frame. All valid candidates are saved in
`valid_cases/`. Candidates with higher fitness than the original frame are
also copied to `interesting_cases/`.

Each case contains the LiDAR scans (`.pcd`) and annotations (`.yaml`) for both
vehicles. To inspect a particular regression, compare the ego-only and fused
detections on that case, then check the corresponding frame in `baseline_cases/`
to see whether the regression was already present before mutation.

### Training the modified models
<img width="1518" height="420" alt="image" src="https://github.com/user-attachments/assets/e142b50b-3d6e-49f7-8f25-2160331a5cc7" />

The ego-preserving / ego-protected variants use the `*_ego_preserving*.yaml`
and `*_ego_protect*.yaml` configs in
[V2V4Real/opencood/hypes_yaml/](V2V4Real/opencood/hypes_yaml/), for example
`point_pillar_early_fusion_ego_preserving.yaml` and
`point_pillar_late_ego_protect.yaml`.

Download the V2V4Real train/validate splits, set `root_dir` and `validate_dir`
in the config, then train from `V2V4Real/` in the `v2v4real` environment:

```bash
cd V2V4Real
python -m opencood.tools.train \
    --hypes_yaml opencood/hypes_yaml/point_pillar_early_fusion_ego_preserving.yaml
```

Add `--pretrain /path/to/baseline/net_epoch*.pth` to initialize from a baseline
checkpoint. Checkpoints are saved to `opencood/logs/<name>_<timestamp>/`.

Evaluate with the standard inference script (use the matching `--fusion_method`):

```bash
python opencood/tools/inference.py \
    --model_dir opencood/logs/<run_dir> \
    --fusion_method early \
    --compare_ego_v2x
```
