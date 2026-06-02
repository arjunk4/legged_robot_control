# Legged Robot Control

This repository contains code for State-Of-The-Art model-based legged robot control paradigms.
The repository is divided into folders with the following contents:
    1. Papers read - contains research papers and articles that have been read and inferred from.

    2. Robots - contains URDF/ MJCF/ similar files storing geometry and mesh data for different robots.

    3. Scripts - python scripts implementing optimal control algorithms.

    4. Traj Opt - contains the basis functions and classes implemented in the python scripts, divided according to sections of any general optimal control problem (OCP).
        a. Robot Model Pinocchio - contains functions implementing dynamics and visualization algorithms from the Pinocchio, Gepetto and MuJoCo libraries.
        b. Cost function - implements the cost function of the OCP.
        c. Constraint set - implements the constraints (inputs, kinematics, dynamics, limits) of the OCP.
        d. Transcription strategy - gives the choice of implementing either one of collocation, shooting or DDP strategies to discretize the OCP according to Direct methodology.
        e. Solver - implements the solution technique to solving the discretized OCP (SQP, MIP...)
        
    5. Dockerfile - containerizes dependencies from Pinocchio, MuJoCo, Gepetto, and Python, enabling code-reproduction and usage by anyone.

## Current contents

- `pinocchio_exercises/directgeom_ur5.py`
- `pinocchio_exercises/pick_and_place.py'
