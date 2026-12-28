# RelAct

Research code for **RelAct: Visually Grounded, Coupling-Adaptive Action Priors for Few-Shot Bimanual Transport of Deformable Objects**.

This repository contains the current RelAct policy, training and Kuavo deployment entry points, offline labels, estimator validation, and the available paper-figure scripts. It is **not** a one-command reproduction of every number in the paper: robot demonstrations, rollout logs, and trained RelAct checkpoints are not released. Some baseline and statistics code is also not included.

## What is included

- `relact/`: CVAE-Transformer policy, relative-pose representation (RPR), bimanual action fusion (BAF), auxiliary heads, and trajectory smoothness regularization (TSR).
- `detr/`: the minimal DETR modules required by the policy.
- `train_relact.py`: paper-default training and controlled ablations.
- `deploy_relact.py`, `relact/kuavo_ros.py`: Kuavo inference, temporal ensembling, action limits, and per-step metric logging.
- `labels/`: coupling-only labels and the SAM 2 / CoTracker3 / RGB-D label pipeline.
- `evaluate_rollouts.py`: a transparent implementation of SR, PD, HFER, Wilson intervals, and task-stratified CMH tests.
- `validation/controlled/`: frozen analytic-towel experiment code, configuration, matrix, and compact formal results.
- `validation/end_to_end/`: XPBD simulation, perception, analysis, tests, and compact deduplicated round-3 results.
- `validation/realworld/`: G1 real-RGB-D estimator analysis, frozen inputs, compact results, and an independent synthetic sign test.
- `paper_figures/`: available redraw scripts and their small tabular inputs.

## Verification

Using the two existing local environments, with no changes to the original source repositories:

- Core policy, dataset, training, checkpoint, geometry, and rollout-evaluation tests: **37 passed**.
- XPBD/perception/metric tests: **30 passed**.
- G1 synthetic twist/shear sign and frame-convention test: **all checks passed**.
- Controlled analytic-towel experiment: all **49 conditions / 19,600 trials** rerun in a new directory. The rerun produced 19,598 successful and two expected insufficient-point trials. `summary.json` and `selectivity.json` exactly match the frozen formal versions; 201 of 204 output-manifest entries have identical SHA-256 hashes, with only `environment.json`, `run.log`, and `run_metadata.json` differing.
- The two available analysis figures, six controlled preview figures, and a synthetic-input qualitative-layout figure were rendered and visually checked.
- The 26-dimensional proprioception, decoder output, offline point tracker, per-step inverse kinematics, and online coupling debouncing are covered by six further tests, added after the runs above: **43 core tests passed** with PyTorch 2.16 on CPU.
- Annular-brim and validity-range study: rerun from scratch; every statistic agrees with the archived results to within 1e-13.

No robot, ROS driver, SAM 2, CoTracker, or full XPBD batch was run during release validation. See [Validation limits](#validation-limits).

## Installation

### Core policy and tests

Python 3.10 was used for the verified core environment. The recorded core packages were NumPy 2.2.6, PyTorch 2.7.1+cu126, torchvision 0.22.1+cu126, h5py 3.16.0, Matplotlib 3.10.9, and pytest 9.2.0.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the PyTorch build appropriate for your CUDA/CPU platform first, if needed.
python -m pip install -r requirements.txt
pytest -q tests
```

ImageNet weights are downloaded by torchvision on the first pretrained training run. Offline tests use `--no_pretrained` internally and do not require that download.

Use separate environments for the heavyweight validation stacks; their requirements are not intended to be installed into the core training environment blindly.

### Offline labels

```bash
python -m pip install -r requirements-labels.txt
```

SAM 2 must be installed from its official source, with a compatible checkpoint. The CoTracker3 offline model is loaded through `torch.hub`. These external sources and weights are not vendored. **CoTracker is distributed under CC BY-NC 4.0; review that noncommercial license before use or redistribution.** See `THIRD_PARTY_NOTICES.md`.

### XPBD and real-RGB-D validation

The recorded XPBD environment used Python 3.12. Install `requirements-e2e.txt` in a separate environment. The real-world analysis additionally uses pandas and MuJoCo; `requirements-realworld.txt` records its direct Python dependencies. Robot-specific SDK source, URDF assets, SAM 2 / CoTracker source, and model checkpoints remain external inputs.

## Demonstration data

Training does not depend on a machine-specific task-configuration file. Paths and episode IDs are explicit.

Each `<dataset_dir>/episode_<i>.hdf5` must contain:

```text
/action                         (T, 26)
/observations/ee_state          (T, 14)
/observations/hand_state        (T, 12)   # policy input and coupling labels
/observations/images/head       (T, H, W, 3), uint8 RGB
```

Additional camera names can be supplied with `--camera_names`. The 26-dimensional action layout is:

```text
[p_L(3), q_L(4), p_R(3), q_R(4), g_L(6), g_R(6)]
```

The 26-dimensional policy state contains the two end-effector poses (14) and the hand joint positions (12, left then right). At deployment, the hand feedback must use the same joint order and units as `hand_state`. Internally, all quaternions are Hamilton `wxyz`, normalized, and canonicalized to a nonnegative scalar part. Set `--quat_order xyzw` (the Kuavo default) or `wxyz` to match the stored HDF5 values; this does not change the internal convention.

## Labels

### Coupling-only labels

These labels support adaptive RPR and fixed/coupling BAF when depth is unavailable. They set `chi=0` for deformation loss and `chi_c=1` for coupling loss. They are insufficient for `--baf deform`.

```bash
python labels/coupling_only_labels.py \
  --dataset_dir data/hat --num_episodes 50 --out_dir labels_c/hat
# Or select non-contiguous episodes explicitly:
python labels/coupling_only_labels.py \
  --dataset_dir data/hat --episode_ids 0 1 2 5 8 --out_dir labels_c/hat_subset
```

### Full RGB-D deformation labels

The full chain is rosbag alignment -> aligned RGB-D extraction -> one SAM 2 prompt per coupling interval -> CoTracker3 tracking -> depth lifting and validity masks -> weighted deformation descriptor.

```bash
python labels/extract_rgbd.py \
  --dataset_dir data/hat --bag_map bag_map.json --out_dir rgbd_out/hat \
  --base_frame <ee_state_base_frame> --camera_frame camera_color_optical_frame

python labels/make_prompts.py \
  --dataset_dir data/hat --num_episodes 50 --out prompts_hat.json --export_only

python labels/generate_labels.py \
  --dataset_dir data/hat --rgbd_dir rgbd_out/hat --prompts prompts_hat.json \
  --out_dir labels_out/hat --num_episodes 50 --save_tracks
```

`bag_map.json` maps episode IDs to bag paths. Review the per-episode overview images and reports before training. The prompt helper iterates contiguous IDs `0..N-1`; prepare the JSON directly for a different ID scheme, or pass explicit `--episodes` to `generate_labels.py`.

## Training

Paper defaults are 50-step chunks, four encoder layers, seven decoder layers, model width 512, FFN width 3200, eight heads, dropout 0.1, latent dimension 32, AdamW with learning rate `1e-5` and weight decay `1e-4`, batch size 8, 5,000 epochs, no validation split, and evaluation of the last checkpoint. The loss weights are `lambda_kl=10`, `lambda_smooth=0.002`, `lambda_aux=0.1`, and `lambda_c=1`.

```bash
python train_relact.py \
  --dataset_dir data/hat --ckpt_dir ckpts/hat_relact \
  --label_dir labels_out/hat --num_episodes 50 --seed 0
```

For non-contiguous data, replace `--num_episodes` with `--episode_ids ...`. For hat data-efficiency runs, keep the full pool and use `--train_subset 30` or `--train_subset 40`; use the same seed policy across compared runs. For leave-one-demonstration-out analysis, pass an explicit ID list excluding the held-out episode and inspect that episode separately with `visualize_gate.py`.

### Ablations

```bash
# ACT
python train_relact.py ... --rpr none    --baf none --no_aux --lambda_smooth 0
# Always-relative RPR
python train_relact.py ... --rpr always  --baf none --no_aux --lambda_smooth 0
# Coupling-adaptive RPR
python train_relact.py ... --rpr adaptive --baf none --lambda_smooth 0
# Fixed-gate BAF
python train_relact.py ... --rpr adaptive --baf fixed --lambda_smooth 0
# Coupling-only BAF
python train_relact.py ... --rpr adaptive --baf coupling --lambda_smooth 0
# Deformation-aware BAF without TSR
python train_relact.py ... --rpr adaptive --baf deform --lambda_smooth 0
```

The ellipsis denotes the required data, checkpoint, label, and episode arguments. Adaptive RPR and coupling/deformation gates require the auxiliary head. Full RelAct is the default command with `--lambda_smooth 0.002`.

### Auxiliary-head and gate diagnostics

```bash
python visualize_gate.py \
  --ckpt_dir ckpts/hat_relact --dataset_dir data/hat \
  --label_dir labels_out/hat --episodes 50 --out gate_hat \
  --ks 1 10 25 49
```

Use held-out episodes for reported accuracy. Horizons outside the actual chunk size are skipped.

## Kuavo deployment

Deployment discards the CVAE encoder and uses `z=0`. Full RelAct evaluation in the paper uses temporal ensembling:

```bash
python deploy_relact.py \
  --ckpt_dir ckpts/hat_relact --temporal_agg --log rollouts/hat_00.npz
```

Without `--temporal_agg`, a chunk is queried every `--h` control steps (default 15). `--dry_run` suppresses robot actions but **still initializes ROS and reads the robot**, so it is not a ROS-free simulator. Review `relact/kuavo_ros.py`, topic names, IK service, control mode, and action limits for the target robot before running without `--dry_run`.

The NPZ log stores `ee_state`, `hand_state`, and `coupling` as numeric per-step arrays, plus actions and query-time gate/auxiliary diagnostics. Object-level `|alpha|`, `|theta|`, and task success must come from the experiment protocol and external outcome records; they are not inferred from these logs.

## Generic rollout evaluation

Create a CSV manifest:

```csv
method,task,rollout,success
ACT,hat,npz/act_hat_00.npz,0
RelAct,hat,npz/relact_hat_00.npz,1
```

Relative rollout paths are resolved from the manifest directory. Each NPZ must contain numeric `ee_state (T, >=14)` and `coupling (T,)` arrays, with positions in metres.

```bash
python evaluate_rollouts.py \
  --manifest rollouts/manifest.csv --out_dir rollout_metrics \
  --dt 0.02 --cutoff 5.0 --cmh ACT RelAct
```

Outputs are `rollout_metrics.csv`, `summary.csv`, and `statistics.json`. SR includes all manifest rows with 95% Wilson intervals. PD uses the first frame of each coupling interval as its reference and takes the largest absolute hand-distance deviation. HFER differentiates both arms' positions within coupling intervals, computes each interval's real FFT, pools energy across intervals and channels, and reports energy strictly above the cutoff. CMH is stratified by task, uses one degree of freedom, and has no continuity correction. On the counts of Table III this gives p = 0.007; with a continuity correction it gives the reported p = 0.011.

**This evaluator is a general implementation written from the definitions in the paper. It is not the original statistics script and has not been validated against the paper's raw rollouts.** The interval-wise PD/HFER conventions must be kept fixed when comparing methods.

## Controlled analytic-towel validation

The frozen six-module implementation and its 49-condition matrix are in `validation/controlled`. To reproduce the complete formal run in a new output directory:

```bash
python validation/controlled/run_experiments.py \
  --out /path/to/new_controlled_run --confirm-new-run
```

The default configuration and matrix resolve beside the script. The recorded run uses NumPy only and takes roughly half a minute on the reviewed machine. Compact formal metrics are under `analysis_v2/`; the original scientific result files are not duplicated in the release.

```bash
python validation/controlled/plot_formal_previews.py \
  --analysis validation/controlled/analysis_v2 --out /path/to/new_previews
```

### Annular brim and validity range

`validation/controlled_brim` reproduces Tables S.III and S.IV and the validity range in Section S.VII-D:

```bash
cd validation/controlled_brim
python experiments.py --trials 400 --out /path/to/new_sheet_run      # sheet row of Table S.III
python experiments_ext.py --out /path/to/new_brim_run                # all other results
```

`experiments_ext.py` reads the sheet row from `results/results.json`, the saved output of `experiments.py`. The archived tables are in `reference/`.

This study uses a different protocol from the controlled towel study above: the sheet measures 0.40 × 0.30 m, and the half-ranges of θ and κ are 1.5 m⁻¹ and 4 m⁻¹ instead of 3 m⁻¹ and 8 m⁻¹. Its nRMSE values are therefore not directly comparable with those of Table S.I. In the validity-range sweep, the noise-free condition uses one trial per amplitude and the default-noise condition 200. The β sweep is parameterized by the engineering shear γ, so the descriptor truth is γ/2, not the `truth` column of the CSV file.

## XPBD end-to-end validation

Run commands from `validation/end_to_end` so its top-level `descriptor`, `sim`, `perception`, and `eval` imports resolve. Invoke analysis entry points as modules (`python -m eval...`), not as direct script paths:

```bash
cd validation/end_to_end
pytest -q tests/test_descriptor.py tests/test_texture.py tests/test_round2.py \
  tests/test_round3.py tests/test_round3_surface.py tests/test_xpbd.py
```

`eval/run_batch.py` (`python -m eval.run_batch`) constructs the original 24 labels / 240 saved entries. `eval/round3_branch_analysis.py` (`python -m eval.round3_branch_analysis`) selects the mask-only unsmoothed branch, and `eval/round3_posthoc_analysis.py` (`python -m eval.round3_posthoc_analysis`) computes the final accuracy/detection analysis. The latter also requires round-2 results and `results/checkpoints/round3_shape/shape_episode.npz`; neither large raw result set is bundled.

The deduplicated export is reproduced with:

```bash
python results_round3_dedup/export_round3_dedup.py \
  --source /path/to/results_round3 \
  --previous /path/to/previous_export_with_pooled_check \
  --output /path/to/new_dedup_export
```

This requires `results.json`, `checkpoints/posthoc_final_analysis.json`, all 240 episode NPZ files, and the previous export's `pooled_check.csv`. The included compact CSV/JSON results document the verified outcome: five duplicated condition groups are removed, leaving **19 independent configurations and 190 independent episodes**. Ten `M=300` episodes have insufficient valid candidate points, not a blanket SAM failure. The current whole XPBD source tree has no complete source-hash manifest tying every file to round 3; only the descriptor hash chain is explicit.

For full simulation/perception runs, provide official SAM 2 and CoTracker source under `validation/end_to_end/third_party/` and the checkpoints expected by `perception/models.py`. Large episodes, rendered frames, videos, caches, and weights are excluded.

## G1 real-world estimator validation

The portable synthetic convention test is:

```bash
python validation/realworld/test_synthetic_sign.py \
  --output /path/to/new_sign_test
```

It uses frozen camera/perception metadata beside the script and checks twist reference/direct signs, the psi correction, shear beta, and rigid-object zero references. It does not use real dual1216 trajectories.

The recording labels used below and inside the frozen files are dual1214 (draped towel, `results/drape`) and dual1216 (twist and shear, `results/twist_shear`).

Compact frozen results reproduce the reported point estimates:

- dual1214 axial/extension: `n=444`, Pearson `r=0.8419155833`.
- dual1214 band kappa/arc reference: `n=444`, `r=0.6935067378`.
- dual1214 droop segment: kappa `n=130`, `r=0.9601787720`; alpha `n=130`, `r=0.9726797713`.
- dual1216 band theta: 166 recorded frames, 154 valid, `r=0.9834060435`.

The complete G1 RGB-D/SAM2/CoTracker/FK/bootstrap pipeline was not rerun. It requires raw RGB-D, robot joint records, URDF/SDK assets, user-reviewed annotations, third-party models, and the original pre-registered directory structure. `g1_twist_shear_analysis.py` now accepts `--readonly-dir` explicitly, but its `--run-dir` must still contain the original preregistered inputs and annotations. The script of the composite G1 figure is not included.

For the Chinese diagnostic plots, `--font-path` accepts a Noto CJK font; otherwise Matplotlib looks up `Noto Sans CJK JP`. This affects only font discovery, not statistics.

## Paper figures

```bash
python paper_figures/fig_analysis.py /path/to/new_figures
python paper_figures/fig_e2e_auc_wide.py \
  paper_figures/data/auc_extracted.json /path/to/new_figures
python paper_figures/make_wide.py \
  --input-dir /path/to/task_images --output /path/to/new_figures/fig_qualitative.pdf
```

`fig_analysis.py` contains the embedded ablation/data-efficiency values of the paper; it does not recompute them from raw rollouts. `fig_e2e_auc_wide.py` is a presentation-layer redraw of values recovered from the original vector PDF, not an independent statistical analysis. `make_wide.py` requires exactly six task images for each `img_{018,089,160,231}_*.png` phase; real robot images are not bundled.

## Validation limits

The following are not included in this repository:

- Full DP and InterACT training implementations.
- Complete formal configurations for all five robot tasks and all methods.
- Raw five-task demonstrations and 25-rollout-per-configuration records.
- The original SR/PD/HFER/object-metric/CMH statistical pipeline.
- Official full-RelAct robot checkpoints; the large reviewed weights were ACT or gate variants.
- The original final composite G1 figure generator.
- Full raw controlled/XPBD/G1 outputs needed to regenerate every downstream table from scratch.

Local paths and a camera serial number were removed from the files listed in `validation/REDACTIONS.json`, which also maps the original SHA-256 values to the released ones. The same file lists the original names of renamed files, which the frozen records still use.

## License and third-party code

The repository retains the ACT MIT license in `LICENSE`; a copy is also provided as `third_party/ACT-LICENSE.txt`. Vendored DETR files retain their Facebook copyright and are accompanied by `third_party/DETR-LICENSE.txt` (Apache 2.0). External SAM 2, CoTracker, Kuavo SDK, and other assets are not relicensed by this repository. See `THIRD_PARTY_NOTICES.md` before distribution.
