# Fixed-camera object removal and robot composition, 2026-12-02

**Retracted as the intended result after user review, 2026-12-02.** The sprite
substitution below was the wrong representation: complete textured object meshes
were already available. More seriously, the archived Shadow plan used a
truncated palm-only assembly and an invented 55 mm mount, omitting the vendor
forearm/wrist and its mounting rotation. These videos are retained only as
diagnostics of the rejected implementation. They are not the requested mesh
composition and do not validate the robot assembly. The correction restores
the vendor chain and requires a newly solved plan; merely moving the rendered
hand would conceal a kinematic error.

## Retarget regression audit, 2026-12-03

The earlier G10_2 control was recovered and its actual files verified. The
190×28 multifinger command has SHA-256
`84a870d67441c9257fc995ed23b801e2bb5d84aec3160cb43e540ccdb4ec7fc7`,
matching the protected `SHA256SUMS`; its source plan and original URDF also
match the embedded hashes. The original source IK reports position RMS
6.145710 mm and p95 15.541502 mm **relative to its Cartesian targets**. Its
minimum floor margin is +2.846506 mm; screened self-clearance is 1 mm plus
0.114373 mm; the retimed all-joint velocity margin is +0.039222 rad/s. These
are kinematic checks, not a physical grasp-success certificate.

The newer path did not reproduce that experiment:

- The old fitter matches human phalanx directions to Shadow segment lengths,
  solves all 22 finger coordinates and penalizes finger proximity. The new
  `shadow_commands` path directly maps human angles, clips them, and keeps
  THJ3/LFJ5 neutral. These are different hand-retargeting methods.
- The old palm target is object-relative during declared contact/carry phases.
  The new full-episode path uses the fitted wrist and a fixed axis conversion.
- The old method uses framewise initialization/IK followed by whole-sequence
  joint, velocity, floor and self-clearance checks, with explicit retiming.
  The new attempt starts a different large batch problem.
- The old virtual robot is palm-only with the declared 55 mm adapter and a
  1 mm screened self-clearance. The corrected model includes the vendor
  forearm, both wrist joints and all 24 hand/wrist coordinates. It cannot
  inherit old arm angles or the old feasibility certificate. The newer 5 mm
  clearance is also a different experimental condition.

The old physics review remains negative for complete task success; its
three-digit carry improvements do not validate stable placement. See
[the original method](2026-10-19-shadow-hand-demo.md) and
[the independently replayed multifinger control](2026-10-25-shadow-multifinger-polisher.md).

The full-episode attempt `20261202T172200-75e0730d89ac` stopped after checkpoint
iteration 10. After the container restart there was no solver process, despite
its manifest still saying `running`. On 2026-12-03 it was marked `interrupted`,
retaining the checkpoint; no completed plan was published.

The controlled migration now preserves the frozen Cartesian palm trajectory
and **bitwise-identical finger commands**, and solves six arm plus two wrist
coordinates for the corrected assembly. Its explicitly matched experimental
clearance is 1 mm, not a claim that the newer 5 mm profile passed. The first
pose/floor-only migration reproduced the old palm poses with 0.006165 mm RMS
but failed screened self-clearance by 0.617384 mm; it was rejected. This is
numerical trajectory reproduction, not measured robotic accuracy. A separate
collision-aware trial uses the same fixed source and threshold. Both reports
are preserved under `data/fixed_camera_removal_20261202/view108/` in
`regression_control_20261203*`; only a trial passing every frame may be rendered
as a checked control. This is a 190-frame regression test, not the full
831-frame production result. The production anatomical/object-relative method
has not yet been restored by these experiment scripts.

The verified-source summary is
`view108/verified_previous_experiment_20261203.json`. The migration script refuses
changed baseline hashes and writes a new directory. Its renderer refuses a
failed control and verifies every encoded H.264 frame PTS against the saved
microsecond command clock; the retimed command clock is not silently replaced
by a fixed recording FPS.

The collision-aware 190-frame migration **passed its kinematic control** with
all frozen finger commands unchanged. Relative to the frozen achieved palm
trajectory, position reproduction RMS is 0.001727 mm, maximum 0.005763 mm and
maximum orientation difference 0.006062°. These are numerical reproduction
errors between command trajectories, not accuracy against a human or physical
robot. The new assembly's minimum floor margin is +2.999879 mm and minimum
screened collision margin is +0.009992 mm **above the declared 1 mm clearance**.
All-joint velocity margin is +0.039222 rad/s after retiming from 6.603945 s to
6.711315 s. Actual joint limits and all saved frames were checked. This does
not assert continuous-time or physical grasp success.

Artifacts: `view108/regression_control_20261203_collision_aware/{candidate.npz,report.json}`.
The reference control now has 30 named commands: six UR joints, two restored
Shadow wrist joints and the original 22 finger commands. The renderer uses
the corresponding original image/object frame at each retimed timestamp.
This explicitly controlled example is a suitable regression anchor for
restoring the former anatomical/object-relative method; the 831-frame path
still requires that integration and its own checks.

The rendered control is
`view108/regression_control_20261203_collision_aware/verified_method_full_mount.mp4`.
All 190 H.264 frames were decoded and their microsecond PTS matched the saved
retimed command timestamps exactly (`video_validation.json`). The visible
objects follow supplied HO-Cap poses; this video validates composition and
kinematic replay, not physical grasp/transport.

## Result and scope

This experiment uses the full HO-Cap `subject_1/20231025_170105` episode:
831 frames, 640×480, 30 fps (27.7 s). It removes the person and four tabletop
props from a photographic camera plate, composites UR10/Shadow and recorded
object layers, and demonstrates replacement of the blue bottle by a jar sprite.
This is a fixed-camera 2.5-D result, not a repaired full 3-D reconstruction.

On visual inspection of this episode **LaMa remains the cleanest background**.
MI-GAN leaves blur and copied structures in large holes. A single FLUX pass
removes the person, blue bottle and orange jar but retains the white bottle and
pink packet. A second targeted pass removes those too, while leaving clear
colour/structure seams. Model age and semantic editing capability did not
predict the best result on these inputs. There is no clean-plate ground truth,
so these are visual observations, not PSNR or physical accuracy claims.

## Inputs and controls

- Episode root is recorded in
  `data/datasets/hocap_full_rig_shadow_20261123/split.json`.
- Final camera: `108222250342`, one of the seven existing fit cameras.
  Reserved camera `046122250168` and reference object/human annotations are
  not used. World is `hocap_tag_1`; K and T are copied without visual adjustment.
- An initial probe of camera `117222250549` had the arm occluding the hand.
  The final camera was chosen for visibility; the robot was not repositioned.
- SAM 2.1 small tracks five IDs from hand-chosen first-frame RGB boxes/points.
  Prompts are in `data/fixed_camera_removal_20261202/prompts-108.json` and copied
  into `view108/inputs/prompts.json`. IDs 1–4 are blue bottle, orange jar, white
  bottle and pink packet; ID 5 is the person. No GT masks/poses are substituted.
- Per-pixel temporal RGB medoids outside the masks provide observed background.
  Never-observed areas and expanded object/shadow regions form a common edit
  mask: **26.78125%** of pixels. Mask padding is conservative and includes some
  unnecessary background above the moving bottle; this contributes to large
  model edits and visible seams. This choice is not an optimal-mask claim.
- First-frame source RGB remains inside edit regions as conditioning for FLUX;
  LaMa and MI-GAN receive the same plate and binary mask. Outside it, outputs
  must be byte-identical to the temporal plate before video encoding.
- One restored plate is reused over all 831 frames. This avoids background
  generation flicker but does not reproduce time-varying scene illumination.

## Methods, provenance and measured times

| Backend | Configuration | Inference for this 640×480 plate | Result |
|---|---|---:|---|
| LaMa | Existing big-lama TorchScript, CUDA | 0.670 s | Cleanest inspected result; soft residual shading remains |
| MI-GAN | Official author ONNX pipeline, CPU 2 threads | 0.817 s | Objects removed, large holes blurred / structures duplicated |
| FLUX.2 Klein Base 4B + Removal LoRA | BF16, CPU offload, seed 17, 50 steps, guidance 4 | 89.296 s | Two foreground props survive the first pass |
| FLUX targeted refinement | Same model; mask of object IDs 3/4 from frame 0, dilated 17 px within original edit mask | See its background.json | Remaining props removed, patch boundaries remain visible |

Times cover restoration calls, not model loading, download, SAM tracking or
video encoding. All inference is local on this host (RTX 5060 Ti 16 GB); no
recording is sent to a remote inference service. The worker's runtime memory
limit was temporarily raised from 20 to 26 GiB for CPU-offloaded FLUX.

Primary sources and published licences:

- [MI-GAN repository](https://github.com/Picsart-AI-Research/MI-GAN) and
  [explicit weight licence](https://github.com/Picsart-AI-Research/MI-GAN/blob/main/LICENSE-WEIGHTS): MIT.
  Author checkpoint repo `andraniksargsyan/migan`, revision
  `406830d0fa60666da0071c342ad2fbc8f30c5c64`, ONNX SHA-256
  `6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b`.
- [FLUX.2 Klein Base 4B model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B): Apache-2.0;
  revision `a3b4f4849157f664bdbc776fd7453c2783562f4d`.
- [Removal LoRA model card](https://huggingface.co/fal/flux-2-klein-4B-object-remove-lora): Apache-2.0;
  revision `0e3f58790356bf1319b263fc56b333c294b42ff7`.
  Valid converted weights SHA-256
  `dc197de62e174863f83fc4052465603f4389de7c3a78e17f3d41a1f6f11488ec`.
  The highlighted image uses red outlines as in the author's example.

The original LoRA filename published at that revision is **truncated**:
58,441,728 bytes with a valid published SHA
`70ceea34a8bcd6e7d0249ba26bb59a3cd8b8c38745fab65a3eb112a5c13e3c69`,
but its safetensors header requires 76,039,072 bytes. This was not a partial
local transfer: both size and checksum match the published artifact. We retain
the failed file and use the complete converted file in the same repository
(76,038,936 bytes), validated by safetensors and successfully loaded by Diffusers.
Download metadata is in `models/reconstruction/removal/downloads.json`;
the corrected fetch script selects the valid converted file for future runs.

The updated CUDA Dockerfile pins the successfully used dependency versions:
Diffusers 0.41.0, Transformers 5.20.2, Accelerate 1.12.0, PEFT 0.18.1,
Hugging Face Hub 1.33.0, Open3D CPU 0.19.0 and imageio-ffmpeg 0.6.0.
This run installed them into the existing worker's persistent user site;
the updated image has not been rebuilt as part of this experiment.

## What is actually inserted

Robot: exact archived UR10/Shadow plan `20261124T113002-543f5e72ea6b`,
named `ur10-shadow`. CAD meshes/materials, 29 joint placements, six arm joint
coordinates, 22 continuous hand commands and integer timestamps are reused.
No new IK or pose adjustment is performed. Two-times supersampling, fixed
ambient/directional lighting and an assumed world z=0 tabletop shadow receiver
are used. Table bounds are explicitly `[-.6,-.35]` to `[.6,.35]` metres.
Lighting and shadow softness are approximations, not recovered measurements.

**The plan still has 197.193 mm palm position tracking RMS and solver status
`max_iterations`.** Videos display that error. This is actual achieved-versus-
target tracking error, not reconstruction accuracy. This experiment cannot
establish a grasp or repaired retargeting. `synthesis_ready=false` and
`grasp_success=unverified` remain in output metadata.

Objects: four independently tracked **recorded RGB-D cutouts** in the captured
camera. Person-mask dilation excludes source human pixels; a small mask halo
preserves some local contact shading. Raw registered depth orders these layers
against robot depth. Missing depth uses a per-object depth percentile, or a
table-plane base estimate when no measured depth exists. These proxies can get
occlusion wrong; they are not generated ground-truth depth.

Explicit substitution: the blue bottle's source layer is omitted and an RGBA
jar asset is inserted at its tracked bottom-centre, preserving asset aspect
ratio and using 0.78 of target-box height. Asset pixels come from frame 830 of
the same recording, where the jar is fully visible. The first attempted asset
from frame 0 was partly hidden behind the bottle; that composition was
interrupted during QA and retained as an error run. The final asset is
`view108/inputs/replacement-jar-visible830.png`.

The inserted jar is a **camera-facing sprite**: target orientation and hidden
surfaces are not estimated; changing viewpoints and proper object contact
shadows are unsupported. Its depth comes from the source target. Missing
target masks hide it rather than inventing motion. Partial occlusion can still
disturb the tracked bounding box and the apparent scale. The source orange jar
remains in place intentionally, so two jars are visible in the replacement.

## Durable runs and videos

All paths below are under the episode's `intermediates/runs/`:

| Stage | Run ID |
|---|---|
| scene_background / LaMa | `20261202T163638-903d52760f7a` |
| scene_background / MI-GAN | `20261202T163653-cb8f77bd5c21` |
| scene_background / FLUX one pass | `20261202T163739-86ca47b18f2a` |
| scene_background / FLUX refinement | `20261202T164300-36b455daf643` |
| synthesis / full robot cache | `20261202T163649-f2fb6d640733` |
| synthesis / initial full model comparison | `20261202T164110-91d9ce16256d` |
| synthesis / rejected partly occluded sprite | `20261202T164600-cf19e6a5bab4` |

Final run pointer: `data/fixed_camera_removal_20261202/view108/composition_final.json`.
Each completed composition contains `videos/comparison.mp4`, per-method videos,
and (with substitution enabled) `videos/object_check.mp4` and
`videos/replacement.mp4`. The object-check layout is original / empty plate on
top, original objects + robot / replacement + robot on the bottom. Comparison
layout is original / LaMa, MI-GAN / FLUX. The initial comparison retains the
failed single-pass FLUX result; the final one uses the separately reported
two-pass refinement, not a claim of equal compute.

## How to improve object removal next

1. **Keep observed background authoritative.** Use temporal unoccluded RGB first;
   inpaint only genuinely unseen support and residual object-shadow regions.
   Avoid a single expanded union of the whole object's trajectory when clean
   temporal evidence already exists there. Separate source-object masks from
   background edit masks and from output alpha mattes.
2. **Remove each prop and its shadow as an explicit unit.** The FLUX failure
   illustrates that a merged large red outline does not guarantee every small
   object is removed. Use instance-conditioned passes, visible residual review,
   and preserve a retry history. Tight semantic masks alone miss soft shadows;
   large dilation alone unnecessarily destroys observed texture.
3. **Improve insertion boundaries before changing the backbone.** Edge matting,
   depth discontinuity rejection, temporal confidence and contact-shadow handling
   matter at least as much as the restoration model. Current mask dilation and
   depth percentiles are demonstrator assumptions. A sprite extracted under
   occlusion must be rejected, as happened here.
4. **Gate the representation by the requested camera motion.** For this fixed
   view, photographed layers are practical. A new viewpoint or object rotation
   requires a complete asset and pose track, with visibility/confidence. A
   cutout cannot supply a missing surface; generative completion must be marked
   as generated and checked across views.
5. **Use a video model only for a remaining temporal problem.**
   [SVOR](https://github.com/xiaomi-research/svor) and
   [Wan VACE](https://github.com/ali-vilab/VACE) from the supplied list are
   candidates for changing backgrounds/occlusion recovery, not methods tested
   here. A fixed clean plate already removes background generation flicker;
   another full video model does not itself solve mask quality, object poses or
   multi-camera consistency.

## Reproduction and validation

Scripts: `prepare_fixed_camera_layers.py`, `fetch_removal_models.py`,
`run_camera_restoration.py`, `run_fixed_camera_robot.py`,
`run_fixed_camera_composition.py`. The production package exposes the same stage
functions through `scene-background`, `scene-render-robot`, `scene-compose`.
The restoration selector in Scene Studio also supports MI-GAN and FLUX.
Full photographic layer authoring/export is not yet a Scene Studio workflow.

The full Docker test suite after the implementation passed: **670 passed,
13 skipped**. Regressions cover protected observed pixels, depth ordering with
partial alpha, empty-layer colour preservation, source-layer omission during
substitution and hiding the replacement when tracking is lost. JS syntax and
`git diff --check` passed. Final video decoding/format checks are stored with
the experiment output rather than inferred from a job merely starting.

## Eight-camera recording, 2026-12-03

Output directory: `data/rig_stack_20261203/`. The recording uses the accepted
`regression_control_20261203_collision_aware/candidate.npz`: 190 states over
6.711315 s, UR10 with the complete vendor Shadow assembly. It does not use or
resume the interrupted 831-frame plan. The four complete textured G10 meshes
follow the supplied HO-Cap poses, indexed through the same saved source-to-action
retiming map. No new IK solve or grasp-success claim is introduced.

All eight captured camera calibrations are used. The output contains eight
640x480 H.264 clips, a 2560x960 4x2 synthetic stack, and a matching stack of
source RGB frames retimed to the action clock. Each video is decoded after
encoding; all 190 integer microsecond PTS must equal the saved action clock.
`rig_manifest.json` lists output hashes, calibration, source/background runs and
the exact control hash. Individual clips, commands and calibration are packaged
in `camera_recordings.zip`.

Background plates use all 831 available RGB frames per camera. Person masks
reuse the seven-camera cleaning run and the existing SAM2 refinements; the
reserved camera gets a separate SAM2.1 video track on CUDA. LaMa restoration
runs on CUDA. The reviewed camera 108 plate is retained. The other cameras
initially showed object-shaped remnants; a broad object-cluster refinement mask
removes the shape/shadow cues left around separate silhouettes, with previous
background pixels outside the edit protected. Initial results and runs remain
available. Residual soft stains and imperfect person-region reconstruction are
still visible; these plates are not certified clean.

Mesh rendering uses NVIDIA Warp 1.10.1 on the RTX 5060 Ti, explicitly on
`cuda:0`, with no CPU rendering fallback. CAD parsing, FK and image I/O remain
host work. CUDA performs mesh placement, shared-BVH ray visibility, bilinear UV
sampling and lighting at 2x supersampling. Reliable measured background depth
uses three temporal samples, local consistency and foreground exclusions;
unknown pixels remain unknown. The visibility tolerance is 2 cm. Shadows use
the same approximate bounded z=0 table proxy, not measured scene relighting.

The original camera positions were not optimized for the robot. Some low
views have little of the tabletop in frame, and the arm can obscure most of
camera 117. These occlusions are retained. The supplied baked mesh textures
also differ in colour from the recording. Photographic restoration is separate
per camera, so generated hidden regions are not guaranteed mutually consistent.
The eighth camera supplies RGB for this requested demo; this is explicitly
**not** an independent held-out reconstruction evaluation. The original 7+1
benchmark split is unchanged. `physics_success=false`, `synthesis_ready=false`.

Reproduce in the CUDA scene image using `prepare_rig_stack.py --stage all`,
`refine_rig_backgrounds.py`, then `render_verified_rig_stack.py`. The preparation
and refinement scripts require CUDA for neural steps. The new renderer has a
real-CUDA analytical test for calibrated texture projection, measured-depth
occlusion and moving-mesh BVH updates. It passed on this GPU; the full Docker
suite passed **675 tests, 13 skipped**. `git diff --check` passed.

## Complete four-object trajectory, 2026-12-03

The requested extension uses all **831 source frames** of the same episode,
the same UR10 + full vendor Shadow assembly, base `[0,-1,0]` / zero RPY,
eight calibrated cameras, photographic plates and textured object meshes.
Control artifacts are in `data/full_shadow_20261203/control/`; recordings are
in `data/rig_stack_full_20261203/`. The source span is 27.666390 s; respecting
the unchanged URDF speed limits gives **29.305032 s**. All source states remain
present. The original 190 commands and their timestamps are bitwise unchanged.

| Source lift interval, inclusive | Object |
|---|---|
| 42–123 | G10_2, white bottle |
| 246–343 | G10_3, packet |
| 470–557 | G10_4, blue bottle |
| 683–776 | G10_1, jar |

The remaining finger poses use the same anatomical segment-direction fit,
with robot phalanx lengths and sampled finger-clearance objective. The
object-relative palm construction is applied separately to each observed lift.
The already polished G10_2 prefix is retained; its object-specific residuals
are not blindly applied to differently shaped props. The same constrained
framewise IK weights, 100-evaluation limit, 3-mm floor reserve, 1-mm screened
self-clearance and all-joint speed retiming are retained. The fast IK branch
skips repeated FCL Jacobians only when its final candidate has inactive
collision penalties; every saved frame is still measured and the entire path
is checked afterwards.

The first full solve failed the original self-clearance threshold at one
state, frame 667: forearm/palm separation was 0.976219 mm. That attempt is
retained as `candidate_before_clearance_refinement.npz` and its report. An
exact-inequality SLSQP refinement of the same eight arm/wrist variables,
with unchanged pose/temporal weights, fixed fingers and unchanged constraints,
corrected this state. The saved float32 path was then completely rechecked and
retimed, including both adjacent segments. No clearance threshold was relaxed.
`clearance_refinement.json` records this explicitly.

The accepted kinematic control has minimum floor margin **2.959 mm**, minimum
screened self-clearance **1.010 mm**, minimum joint margin `9.448e-8 rad`,
and saved segment-speed margin **0.039217 rad/s**. Achieved-versus-desired palm
position RMS is **0.709 mm**, maximum **4.051 mm**; maximum orientation residual
is **2.188 degrees**, outside the lift phases. These are IK self-consistency
residuals, not tracking accuracy against independent ground truth. The explicit
full-path gate allows 20 mm outside carry and requires at most 1.5 mm / 1 degree
during every lift, together with all configured geometric and speed limits.
Checks cover saved states and segment speeds; they do not prove swept-volume
clearance between states or dynamic feasibility.

The full recording exports eight individual views, the 4x2 stack, its retimed
source-RGB counterpart, and camera 108 original/robot comparison. Each video
must decode to 831 frames with the exact saved action PTS. The original
background images, background depth and camera calibration are reused by
content; no additional neural restoration or new camera placement is involved.
Mesh rendering runs on CUDA. Previously reported photographic artifacts,
baked-texture colour differences and arm occlusions remain visible.

Object poses remain supplied recording tracks, independent of simulated
contact. This is a complete **kinematic rendering demonstration**, not evidence
that four physical grasps or placements succeeded. Scene-object collision,
contact stability and hardware execution are not validated;
`hardware_or_physics_success=false`, `synthesis_ready=false`.

Scripts: `retarget_full_shadow_control.py`, then if needed
`refine_full_shadow_clearance.py` and another full validation via
`retarget_full_shadow_control.py --stage solve`; preparation via
`prepare_full_rig_stack.py`; rendering via `render_verified_rig_stack.py`
with `--control data/full_shadow_20261203/control --out data/rig_stack_full_20261203
--comparison-camera 108222250342`. Initial failed results and the checked short
prefix remain available separately.

Final validation: **all 11 videos decode to 831 frames with exact action PTS**.
Output hashes, unchanged prefix commands/timestamps and identical eight-camera
calibration/background/depth files were verified after encoding.
`full_episode_validation.json` records the checks; `camera_recordings.zip`
contains the individual videos, synthetic stack, original/robot comparison,
commands, calibration and retarget reports. Full Docker tests passed
**675 tests, 13 skipped**; JS syntax and `git diff --check` passed.
