# Quadruped Jumping Example

This folder contains a small Go2 jumping demo built on Fatrop, CasADi, and Pinocchio.

## Files

- `quadruped_jumping_ocp.py` — main optimal control problem. It builds the 3-phase jumping trajectory, solves it with Fatrop, and saves the result to `logs/quadruped_jumping_pinocchio.json`.
- `stationary_torque_qp.py` — helper module used by the OCP to compute warm-start torques and acceleration functions for constrained and unconstrained dynamics.
- `plot_quadruped_jumping_trajectories.py` — loads the saved JSON results and plots joint positions, base motion, velocities, and torques.
- `visualize_quadruped_jumping.py` — replays the saved trajectory with Pinocchio’s `MeshcatVisualizer`.
- `logs/quadruped_jumping_pinocchio.json` — generated output containing the optimized trajectories.

## Essential Python packages

The current Conda environment used for this example contains these core packages and versions:

- Python 3.14.2
- casadi 3.7.0
- example-robot-data 4.2.0
- pinocchio 3.8.0
- pinocchio-python 3.8.0
- numpy 2.3.5
- scipy 1.16.3
- matplotlib 3.10.8
- ipopt 3.14.19
- libfatrop 0.0.4

Optional for visualization:

- meshcat

## Recreate the environment

### 1) Create and activate a Conda environment

```bash
conda create -n fatrop-go2 python=3.14.2 -c conda-forge
conda activate fatrop-go2
```

### 2) Install the required packages

```bash
conda install -c conda-forge \
  casadi=3.7.0 \
  example-robot-data=4.2.0 \
  pinocchio=3.8.0 \
  pinocchio-python=3.8.0 \
  numpy=2.3.5 \
  scipy=1.16.3 \
  matplotlib=3.10.8 \
  ipopt=3.14.19 \
  libfatrop=0.0.4
```

If `meshcat` is not already available:

```bash
pip install meshcat
```

## Run the example

### Solve the OCP

```bash
python examples/quadruped_jumping_ocp.py
```

This creates `logs/quadruped_jumping_pinocchio.json`.

### Plot the results

```bash
python examples/plot_quadruped_jumping_trajectories.py \
  --json-path logs/quadruped_jumping_pinocchio.json
```

### Visualize the trajectory

```bash
python examples/visualize_quadruped_jumping.py \
  --json-path logs/quadruped_jumping_pinocchio.json \
  --speed 1.0
```

## Notes

- The example assumes the Go2 robot model from `example-robot-data`.
- The main script uses the Fatrop CasADi solver plugin, so the Fatrop library MUST be installed or built successfully.
- The plotting and visualization scripts only need the generated JSON file.