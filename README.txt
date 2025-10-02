README.txt

What is being simulated
-----------------------
This model demonstrates a 2D finite element simulation of a cantilever beam subjected to a time-varying disturbance force and actively controlled using an Active Tuned Mass Damper (ATMD) represented as an FMU. The beam is meshed with Q4 plane-stress elements and solved with Newmark-β integration. The disturbance force comes from a ForceFMU.fmu, while the ATMD control law is provided by an ATMD.fmu.

The simulation compares two cases:
- ATMD OFF – the beam responds only to the disturbance.
- ATMD ON – the controller applies a counteracting force based on tip displacement and velocity.

Results are visualized as:
- Beam deformation colored by von Mises stress,
- Disturbance, control, and total forces vs time,
- Overlay of tip displacement for ATMD OFF vs ON.

This setup highlights why FMUs are useful: they allow coupling of an external controller with a structural FE solver in real time, which is not possible with a static load table.


Steps to run the model
----------------------

1. Requirements
   - Python 3.9+
   - Install dependencies:
     pip install numpy matplotlib fmpy

2. Files required
   - cantilever_2D_with_atmd_compare.py (the driver script)
   - ForceFMU.fmu (disturbance force generator FMU)
   - ATMD.fmu (active damper FMU)

   Keep all files in the same folder.

3. Run the simulation
   python cantilever_2D_with_atmd_compare.py

4. View results
   - The left panel shows beam deformation with von Mises stress (MPa).
   - The middle panel shows forces vs time (disturbance, ATMD, total).
   - The right panel overlays tip displacement (mm) for ATMD OFF vs ATMD ON.

5. Adjust parameters
   - To amplify disturbance: edit disturb_scale in the script.
   - To change controller strength: modify gain_scale or force_limit.
   - For clearer comparison: increase disturbance to 3–5× and rerun.
