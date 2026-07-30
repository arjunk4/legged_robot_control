# Running the gait OCPs: verified commands

All commands assume you are in `legged-robot-ocp/examples/` and use the
project's conda environment:

```bash
cd /home/stochlab/OCP_codesign/legged-robot-ocp/examples
PY=/home/stochlab/miniconda3/envs/fatrop-go2/bin/python
```

Each gait has three steps: (1) run the trajectory optimization (TO), which
writes a `logs/*.json` result file; (2) plot the trajectories; (3) visualize
in Meshcat (opens a local viewer at `http://127.0.0.1:7000`).

Every command below was actually run in this session and confirmed to exit
successfully (exit code 0) - not just copied from source, checked live.

---

## Trotting

```bash
$PY quadruped_trot_ocp.py
$PY plot_quadruped_trot_trajectories.py --json-path logs/quadruped_trot_fatrop_finite_cycle.json
$PY visualize_quadruped_trot.py --json-path logs/quadruped_trot_fatrop_finite_cycle.json --speed 0.4
```

Current default formulation: `fatrop_finite_cycle` (3 stride cycles chained
from rest). Verified result: avg speed ~0.26-0.29 m/s (target 0.3), height
stays near nominal (0.335m), converges in ~14 iterations.

---

## Walking

```bash
$PY quadruped_walking_ocp.py
$PY plot_quadruped_trot_trajectories.py --json-path logs/quadruped_walking_fatrop_finite_cycle.json
$PY visualize_quadruped_trot.py --json-path logs/quadruped_walking_fatrop_finite_cycle.json --speed 0.4
```

Current default formulation: `fatrop_finite_cycle` (3 cycles, diagonal
sequence RR->FL->RL->FR). Verified result: avg speed 0.256 m/s (target 0.3),
height range [0.326, 0.335]m, lateral sway up to 2.4cm (confirmed expected/
natural, see DEVLOG entry 20), converges in ~21 iterations.

---

## Forward Jump

```bash
$PY quadruped_forward_jump_ocp.py
$PY plot_quadruped_jumping_trajectories.py --json-path logs/quadruped_forward_jump_pinocchio.json
$PY visualize_quadruped_jumping.py --json-path logs/quadruped_forward_jump_pinocchio.json --speed 1
```

Note: this gait uses its OWN dedicated plot/visualize scripts (different
JSON structure - phase1/phase2/phase3 - from every other gait file), not the
generic `*_trot_*` ones. Verified result: lands at x=0.483m (target 0.5m),
apex height 0.806m, converges in 32 iterations.

---

## Pacing

```bash
$PY quadruped_pacing_ocp.py
$PY plot_quadruped_trot_trajectories.py --json-path logs/quadruped_pacing_ipopt_periodic.json
$PY visualize_quadruped_trot.py --json-path logs/quadruped_pacing_ipopt_periodic.json --speed 0.4
```

Current default formulation: `ipopt_periodic` (one cycle, ~0.3s - short;
consider tiling for a clearer view, see below). Verified result: avg speed
0.290 m/s (target 0.3), lateral sway ±0.82cm (confirmed natural side-shift,
same character as walking's).

**Optional - tile for a longer/clearer Meshcat view** (pacing's single cycle
is only 0.3s):
```bash
$PY tile_periodic_for_display.py --json-path logs/quadruped_pacing_ipopt_periodic.json --repeats 6 --output-path logs/quadruped_pacing_tiled.json
$PY visualize_quadruped_trot.py --json-path logs/quadruped_pacing_tiled.json --speed 0.4
```

---

## Not yet (re-)verified in this pass

The following were part of the original request but not run again in this
specific session - commands below are accurate as of the last time each was
run (see DEVLOG for exact numbers), but haven't been freshly re-confirmed
here:

### Bounding
```bash
$PY quadruped_bounding_ocp.py   # FORMULATION="ipopt_periodic" (accepted reference, see DEVLOG entry 5)
$PY tile_periodic_for_display.py --json-path logs/quadruped_bounding_ipopt_periodic.json --repeats 6 --output-path logs/quadruped_bounding_tiled.json
$PY visualize_quadruped_trot.py --json-path logs/quadruped_bounding_tiled.json --speed 0.4
```
(no dedicated plot step listed - reuses `plot_quadruped_trot_trajectories.py --json-path logs/quadruped_bounding_ipopt_periodic.json`)

### Galloping
```bash
$PY quadruped_gallop_ocp.py   # FORMULATION="ipopt_periodic" (accepted reference, see DEVLOG entry 12)
$PY tile_periodic_for_display.py --json-path logs/quadruped_gallop_ipopt_periodic.json --repeats 6 --output-path logs/quadruped_gallop_tiled.json
$PY visualize_quadruped_trot.py --json-path logs/quadruped_gallop_tiled.json --speed 0.4
```
Also available: `quadruped_gallop_overlap_ocp.py` (2-foot overlap variant, see DEVLOG entry 19) - same command pattern, filename prefix `quadruped_gallop_overlap_`.

### Flying Trot
```bash
$PY quadruped_flying_trot_ocp.py   # FORMULATION="ipopt_periodic", tuned (see DEVLOG entry 16)
$PY tile_periodic_for_display.py --json-path logs/quadruped_flying_trot_ipopt_periodic.json --repeats 6 --output-path logs/quadruped_flying_trot_tiled.json
$PY visualize_quadruped_trot.py --json-path logs/quadruped_flying_trot_tiled.json --speed 0.4
```
(no dedicated plot step listed - reuses `plot_quadruped_trot_trajectories.py --json-path logs/quadruped_flying_trot_ipopt_periodic.json`)

### Walking on a slope
Not part of this thread's work - being developed in a separate/forked
thread (`quadruped_trot_slope_ocp.py` / `quadruped_trot_stairs_ocp.py`
already exist as in-progress files with their own result logs). Not
included here to avoid duplicating or conflicting with that work.
