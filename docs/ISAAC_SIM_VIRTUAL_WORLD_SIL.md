# NVIDIA Isaac Sim / OpenUSD Virtual World Software-in-the-Loop (SIL) Rehearsal

> **Auto-Lab Ecosystem Role**: Layer `L4 - Digital-Twin Rehearsal & Default-Deny Verification` in [Robot AI Auto-Lab (`auto-lab`)](https://github.com/yaniguan/auto-lab) ([`lab-rehearsal`](https://github.com/yaniguan/lab-rehearsal)).

---

## 1. Motivation & Scope

Discrete-event liquid-handling digital twins (`lab_rehearsal.core`) catch pipette range errors, reservoir starvation, well overfills, tip cross-contamination, and unsealed high-temperature incubation on a stationary deck. However, autonomous wet-lab workcells couple **benchtop liquid-handling protocols** with **embodied mobile sample couriers** such as the **14-DoF bipedal Microduck (`microduck_courier`)** transporting freshly activated assay plates and vials across laboratory corridors to thermal-quench cyclers and refrigerated centrifuges.

In real multi-station wet-lab execution, failure modes emerge at the **intersection of protocol semantics and 3D physical dynamics**:

1. **Unsealed-Vial Walking Slosh Spills (`unsealed_vial_slosh_spill`)**: Bipedal heel-strike harmonics and torso sway excite first-mode cylindrical free-surface waves inside unsealed courier vials, spilling bio-reagents over the open rim even when discrete deck bookkeeping shows valid liquid volumes.
2. **Obstacle-Detour Thermal-Quench Deadline Misses (`thermal_quench_deadline_miss`)**: Mobile reagent carts or service cones blocking the direct line-of-sight corridor trap greedy local reactive navigation in slow sidestepping detours, missing strict post-incubation thermal-quench windows (`<= 13.5 s`).
3. **Wet-Floor Low-Friction Slip Hazards (`low_friction_slip_hazard`)**: Specular buffer or detergent spill patches (`mu_d in [0.07, 0.12]` vs dry epoxy floor `mu_d in [0.70, 0.84]`) violate the bipedal single-support Coulomb traction cone during nominal walking strides.

`src/lab_rehearsal/isaac_virtual_world_sil.py` extends `lab-rehearsal` into a **3-step OpenUSD (`#usda 1.0`) & NVIDIA Isaac Sim compatible Virtual World Software-in-the-Loop (SIL) Rehearsal Engine + Replicator Synthetic Dataset Generator** that stress-tests candidate protocols and Microduck routes across `N` domain-randomized virtual worlds *before* real hardware execution.

```mermaid
flowchart LR
    URDF["14-DoF Microduck URDF + 3 Workcell Stations"] --> USD1["Step 1: OpenUSD (#usda 1.0) Articulations + Preflight Gate"]
    USD1 --> DR["Step 2: SimReady Assets + Seeded Domain Randomization"]
    PROT["Candidate Deck Protocol + Courier Quench Mission"] --> SIL["Step 3: Protocol + Microduck Physics SIL"]
    DR --> SIL
    SIL --> GATE{"100% SIL Pass Across N Worlds?"}
    GATE -- "Faults Detected" --> REPAIR["auto_seal + A* route_replan"]
    REPAIR --> SIL
    GATE -- "Approved (N/N)" --> EXPORT["Replicator COCO 2D BBoxes + Semantic Histograms + Counterfactual Episodes"]
```

---

## 2. Three-Step Architecture

### Step 1: Microduck & Workcell Robot Import (`#usda 1.0` + Preflight Gate)

- **14-DoF Bipedal Microduck Wet-Lab Courier (`build_microduck_courier_urdf`, `parse_urdf_articulation`)**:
  - `base_link` torso + `backpack_rack_link` (4-vial courier dock) + motorized `beak_latch_yaw` hermetic seal actuator.
  - Left and right 5-DoF legs (`hip_yaw`, `hip_roll`, `hip_pitch`, `knee_pitch`, `ankle_pitch`) and 3-DoF neck/head (`neck_pitch`, `head_pan`, `head_tilt`).
  - Six onboard sensors (`REQUIRED_MICRODUCK_SENSORS`): `head_rgbd_camera` (`128x128`, `70 deg` FOV), `head_tof_range_array` (9-ray horizontal hazard scan), `torso_imu_6axis`, `backpack_slosh_conductance_probe`, `left_foot_contact_sensor`, and `right_foot_contact_sensor`.
- **Workcell Instrument Station Articulations (`build_workcell_station_articulations`)**:
  - `liquid_handler_station` (`Station_Prep_Deck`: 3-DoF prismatic XYZ pipette gantry + plunger, `deck_overhead_camera`, `pipette_pressure_probe`).
  - `thermal_cycler_station` (`Station_Thermal_Quench`: motorized `cycler_lid_hinge` revolute joint + `peltier_block_contact_sensor`).
  - `centrifuge_station` (`Station_Centrifuge_Quench`: motorized `centrifuge_lid_hinge` + `centrifuge_rotor_spindle` + `rotor_imbalance_imu`).
- **Fail-Closed Preflight Validator (`validate_workcell_articulations`)**:
  - Verifies positive link masses and principal inertia tensors satisfying the rigid-body triangle inequality ($I_{xx} + I_{yy} \ge I_{zz}$).
  - Verifies non-degenerate actuated joint limits (`lower < upper`), home posture inclusion, positive PD drive stiffness/damping, and **Snap-to-Limits** clamping across extreme perturbations (`20` total actuated DoF across `25` rigid links).
  - Verifies bipedal static Center-of-Mass (`3.92 kg`, CoM `(-0.0008, 0.0, -0.0439) m`) projects inside the dual-foot support polygon with Zero-Moment-Point (ZMP) static margin **`+0.0658 m` (`65.8 mm >= 15.0 mm`)**.
  - Verifies kinematic tree acyclicity and all `10` sensor mounts (valid parent link, unit quaternion norm, positive sampling rate, and non-occluded forward optical axis).
- **OpenUSD Stage Emitter (`compile_workcell_articulations_to_usda`)**:
  - Emits standards-compliant ASCII `#usda 1.0` (`metersPerUnit = 1.0`, `upAxis = "Z"`) with `PhysicsScene`, `PhysicsArticulationRootAPI`, `PhysxArticulationAPI`, `PhysicsRigidBodyAPI`, `PhysicsMassAPI`, `PhysicsCollisionAPI`, `PhysicsRevoluteJoint` / `PhysicsPrismaticJoint`, and `PhysicsDriveAPI`.

### Step 2: SimReady Workcell Scene & Domain Randomization

`sample_simready_workcell_world` and `compile_simready_world_to_usda` populate each virtual world (`world_seed = base_seed + world_index * 7919`) with physically calibrated SimReady assets carrying `PhysicsCollisionAPI`, `PhysicsMaterialAPI` (`staticFriction`, `dynamicFriction`, `restitution`), `UsdPreviewSurface` PBR shaders, and Omniverse Replicator `SemanticsAPI:class` (`semantics:labels:class`) tags across 8 semantic categories:

| Category ID | `semantics:labels:class` | Representative SimReady Prim | Physical & Material Calibration |
|---:|---|---|---|
| `1` | `lab_floor` | `LabFloor` | Anti-slip epoxy floor, $\mu_d \in [0.70, 0.84]$, roughness `0.62` |
| `2` | `microplate` | `PrepAssayPlate96` | Opentrons `corning_96_wellplate_360ul_flat` (`127.76 x 85.47 x 14.22 mm`), `0.068 kg` |
| `3` | `sample_vial` | `CourierSampleVial_1..4` | `4 x 25 mL` wide-mouth courier vials ($R = 14.5\text{ mm}, H = 42.0\text{ mm}$), fill $f \in [0.78, 0.86]$ |
| `4` | `reagent_reservoir` | `ReagentReservoir12Col` | Opentrons `nest_12_reservoir_15ml` (`127.76 x 85.48 x 31.40 mm`), `0.145 kg` |
| `5` | `thermal_cycler` | `ThermalCyclerQuenchUnit` | Rapid `4 C` Peltier quench dock at `(2.55, 0.65, 0.54) m` |
| `6` | `centrifuge` | `RefrigeratedCentrifugeUnit` | Refrigerated spin-down station at `(2.75, -0.75, 0.56) m` |
| `7` | `mobile_obstacle` | `MobileObstacle_1..3` | Corridor reagent carts and safety cones with dynamic drift velocity |
| `8` | `wet_floor_patch` | `WetFloorPatch_1..2` | Low-friction specular spill patches ($\mu_d \in [0.07, 0.12]$, roughness `0.05`) |

### Step 3: Coupled Protocol + Robot SIL Physics & Replicator Export

During each SIL rollout (`run_sil_episode`, `dt = 0.10 s` with `10x` slosh sub-stepping), the engine evaluates:

1. **Deck Protocol Verification (`lab_rehearsal.core.rehearse` + `verify`)**: Checks all volumetric, tip-hygiene, and `high_temp_requires_seal` (`>= 80 C` incubation) invariants.
2. **Exact State-Transition Cylindrical Bessel Free-Surface Slosh**:
   Propagates the first antisymmetric cylindrical slosh mode ($\xi_{11} = 1.8412$) with capillary Bond-number correction:
   $$\omega_{11} = \sqrt{\frac{\xi_{11}}{R}\left(g + \frac{\sigma \xi_{11}^2}{\rho R^2}\right)\tanh\!\left(\frac{\xi_{11} h_{\text{liq}}}{R}\right)}, \qquad \ddot{\eta} + 2\zeta\omega_{11}\dot{\eta} + \omega_{11}^2\eta = a_{\text{walk}}(t)$$
   using the exact analytical damped-oscillator matrix exponential and mass-conserving rim weir overflow whenever unsealed wave crest elevation exceeds dynamic vial freeboard.
3. **Coulomb Foot-Floor Friction Cone**: Monitors single-support stance horizontal shear demand $\gamma_{\text{traction}}(t) = \|a_{\text{horiz}}(t)\| / g$ against local surface friction $\mu_d(x, y)$, integrating breakaway foot slip whenever $\gamma_{\text{traction}}(t) > \mu_d(x, y)$.
4. **SIL-Guided Automatic Repair (`auto_seal + route_replan`)**:
   - `auto_seal`: Inserts `{"op": "seal", "loc": "plate:A1"}` prior to `85 C` heated activation, locks the Microduck backpack PTFE vial caps, and engages compliant heel-strike damping.
   - `route_replan`: Plans a 2D hazard-aware A* path (`0.10 m` grid, `0.27 m` obstacle clearance + `0.15 m` wet-patch buffer, `22x` wet-patch traversal penalty) combined with bipedal stance-pivot heading alignment and friction-cone velocity capping.

---

## 3. Verified `2x2` Factorial SIL Benchmark (`N = 24` & `N = 48` Worlds)

Running `python -m lab_rehearsal.isaac_virtual_world_sil --worlds 24` (seed `20261216`) yields clean orthogonal separation across all four policy modes:

| Policy Mode | Worlds Passed (`N=24`) | Worlds Passed (`N=48`) | Core Seal Violations | Slosh Spills | Quench Deadline Misses | Wet-Floor Slips | Mean / Max Quench Time (`<= 13.5 s`) | Mean Peak Slosh (`mm`) | Mean Spilled Vol (`uL`) | Max Foot Slip (`m`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unrepaired` | `0/24 (0.0%)` | `0/48 (0.0%)` | `24` | `24` | `24` | `20` | `25.19 s / 45.00 s` | `13.09` | `3584.25` | `0.3400` |
| `auto_seal_only` | `0/24 (0.0%)` | `0/48 (0.0%)` | **`0`** | **`0`** | `24` | `20` | `25.19 s / 45.00 s` | **`4.16`** | **`0.00`** | `0.3400` |
| `route_replan_only` | `0/24 (0.0%)` | `0/48 (0.0%)` | `24` | `24` | **`0`** | **`0`** | **`7.13 s / 7.50 s`** | `17.96` | `11714.00` | **`0.0000`** |
| **`auto_seal_plus_route_replan`** | **`24/24 (100.0%)`** | **`48/48 (100.0%)`** | **`0`** | **`0`** | **`0`** | **`0`** | **`7.13 s / 7.50 s`** | **`5.16`** | **`0.00`** | **`0.0000`** |

- At `N = 24` worlds (`24/24` pass), the 95% upper failure-probability confidence bound is `0.1013` (Wilson) / `0.1173` (exact Clopper-Pearson); at `N = 48` worlds (`48/48` pass), both shrink monotonically with zero violations.

---

## 4. Replicator-Compatible Synthetic Dataset Export & Quickstart

### CLI Execution (Headless OpenUSD or NVIDIA Isaac Sim Python)

```bash
# Standard headless Python (zero GPU / Isaac Sim runtime required):
PYTHONPATH=src python -m lab_rehearsal.isaac_virtual_world_sil --worlds 24 --export-dir /tmp/isaac_sil_dataset

# Inside NVIDIA Isaac Sim 4.5 / 5.0 Python environment:
./python.sh -m lab_rehearsal.isaac_virtual_world_sil --worlds 24 --export-dir /tmp/isaac_sil_dataset
```

### Exported Files (`export_replicator_sil_dataset`)

1. `microduck_workcell_articulations.usda` & `simready_workcell_world_000.usda`: Inspectable ASCII `#usda 1.0` stages ready to open directly in NVIDIA Omniverse / Isaac Sim (`File -> Open`).
2. `bbox_2d_tight_coco.json`: MS-COCO 2D tight bounding boxes (`2,984` keyframes, `5,912` depth-sorted occlusion-aware annotations across 24 worlds x 4 policies) projected through Microduck's `head_rgbd_camera`.
3. `semantic_class_histograms.jsonl`: Per-frame `128x128` (`16,384` px) semantic segmentation pixel counts and normalized class fractions across all 8 `SemanticsAPI` classes.
4. `trajectory_traces.jsonl`: Full time-series kinematic, slosh wave, dynamic freeboard, Coulomb traction ratio, 9-ray ToF, 6-axis IMU, and 14-DoF joint traces.
5. `counterfactual_episodes.jsonl` & `dataset_manifest.json`: Paired same-seed (`counterfactual_group_id`) fault vs recovery episodes providing `(initial_obs_vector, action_intervention_vector, terminal_outcome_vector)` tuples for `RehearsalJEPA` and action-conditioned world-model pretraining.

---

## 5. References

- [OpenUSD Specification & UsdPhysics Schema](https://openusd.org/release/api/usd_physics_page_front.html)
- [NVIDIA Isaac Sim URDF Importer & SimReady Specification](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
- [NVIDIA Omniverse Replicator Synthetic Data Generation](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator.html)
