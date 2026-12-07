# Pulmonary Artery XPBD

Research code for comparing pulmonary artery deformation computed by extended position-based dynamics (XPBD) with finite-element (FEM) reference trajectories. The project evaluates computational budget, displacement calibration across geometries, deformation patterns, and force residuals.

- `calib_xpbd/` contains FEM reference and XPBD comparison code.
- `src/` contains numerical and GPU support code.
- `tests/` contains project tests. Some require the original research workspace and data.
- `unity-viewer/` is a Unity project for comparing saved displacement trajectories.

Patient-derived meshes and trajectories are managed separately. The numerical workflows require compatible research inputs and a configured data layout. The CUDA path also requires a compatible NVIDIA environment. The Unity viewer consumes exported comparison data.

Run the FEM entry point help from the repository root with `python -m calib_xpbd.run_fem_reference --help`.
