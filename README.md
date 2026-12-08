# Infinite-Horizon Ergodic Control via Kernel Mean Embeddings
This is a demo repository for the CDC 2026 Paper: [Infinite-Horizon Ergodic Control via Kernel Mean Embeddings](https://arxiv.org/abs/2604.01023).

## Setup
```
pip install -r requirements.txt
```
`ffmpeg` must be on your path to write the videos. For GPU, use `jax[cuda12]` in place of `jax`.

## Experiments
The repo is organized into 3 separate experiment folders (control_law, long_horizon, and two_step) and a central methods folder for the foundational scripts. Run demo scripts from inside their respective folders: `run_exploration.py` saves the results to `outputs/`, `plots.py` saves any relevant plots to `images/`, and `animate.py` renders a video from them to `videos/`.

| Folder | Demo | Output |
|---|---|---|
| `control_law/` | Infinite-horizon ergodic control law over a 2D Gaussian mixture with constant per-step computational cost. | `videos/control_law.mp4`, `images/comp_cost.png` (from `plots.py`) |
| `two_step/` | Two trajectories on the bunny. The second plans around the first's visitation as represented in a kernel mean embedding. | `videos/two_step.mp4` |
| `long_horizon/` | Receding-horizon KME controller run for 5,000 steps over the Stanford dragon. | `videos/long_horizon.mp4` |

For example:
```
cd long_horizon
python run_exploration.py
python animate.py
```

`methods/` holds the shared controller (`rt_emmd_lib.py`), the kernel mean embedding (`kme_comp.py`) and the augmented Lagrangian solver (`solver_jaxopt.py`). `obj_files/` holds the meshes.

## Citation
```
@misc{hughes2026infinitehorizonergodiccontrolkernel,
      title={Infinite-Horizon Ergodic Control via Kernel Mean Embeddings},
      author={Christian Hughes and Ian Abraham},
      year={2026},
      eprint={2604.01023},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2604.01023},
}
```
