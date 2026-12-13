"""
viki.cli
--------
Thin command-line surface over the pipeline stages. Same package API the web
server calls — the CLI just parses args and prints results.

    viki record  --task "pick cube" --seconds 10
    viki perceive <episode>             # stable fused + hand_fit by default
    viki extract  <episode>
    viki cloud    <episode>            # raw/ -> cloud/ (viewer point cloud)
    viki auto-prompts <episode>        # calibrated foreground -> SAM prompts
    viki segment  <episode> ...        # prompted SAM 2.1 masks [+ RGB-D lift]
    viki object-model <episode>        # semantic cloud -> compact rigid models
    viki scene <episode>               # auto-prompts -> masks -> 3-D -> models
    viki object-relative <episode>     # object frames + hand/plan -> relative tracks
    viki prepare  <episode>
    viki geometry-fit <episode>        # clean cln -> anatomical A/B variants
    viki retarget <episode> --robot ur3
    viki replay   <episode>            # optional offline dry-run
    viki label    <episode> --task "..." --outcome good
    viki export   --out data/datasets/pick <episode>...
    viki run      <episode>            # core pipeline; --scene-objects adds scene branch
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from viki.contracts import Episode


def _episode(arg: str) -> Episode:
    return Episode(root=Path(arg))


# ─────────────────── shared offline workflow boundary ───────────────────
#
# Every offline stage that has a canonical kind in ``viki.workflows`` goes
# through normalize-then-execute here, so the CLI, the durable queue and the
# web enqueue path build the same pinned request and fingerprint. No stage
# algorithm lives in this module.


def _offline_config(path: str) -> dict:
    import json
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise SystemExit("--config-json must contain a JSON object")
    return value


def _offline_queue(queue=None):
    from viki.config import load
    return Path(queue or load().SCENE_JOBS_DIR)


def _normalized_request(kind: str, ep: Episode, config: dict, *,
                        plan_id=None, lane=None) -> dict:
    from viki.workflows import normalize_operation
    options = {} if lane is None else {"lane": lane}
    if plan_id is not None:
        options["plan_id"] = plan_id
    return normalize_operation(ep, kind, config, **options)


def _workflow_result(kind: str, ep: Episode, config: dict, *,
                     plan_id=None, lane=None):
    from viki.workflows import execute_operation
    request = _normalized_request(kind, ep, config, plan_id=plan_id, lane=lane)
    return execute_operation(request)


def _job_envelope(job) -> dict:
    return {"fingerprint": job["request"]["fingerprint"], "job_id": job["id"],
            "kind": job["kind"], "lane": job["lane"], "state": job["state"]}


def _enqueue_operation(kind: str, ep: Episode, config: dict, *,
                       plan_id=None, queue=None) -> dict:
    from viki.jobs import OfflineJobStore
    options = {} if plan_id is None else {"plan_id": plan_id}
    return OfflineJobStore(_offline_queue(queue)).submit_operation(
        ep, kind, config, **options)


# ─────────────────────────── stage handlers ────────────────────────────


def _cmd_record(a) -> None:
    from viki.cameras.manager import CameraManager
    from viki.cameras.record import SceneRecorder

    mgr = CameraManager()
    discovered = mgr.list_devices()
    devices = a.cameras or [
        *discovered.get("realsense", []), *discovered.get("kinect", []),
    ]
    try:
        kinect_ids = [device_id for device_id in devices if device_id.startswith("kinect_")]
        if len(discovered.get("kinect", [])) >= 2 and kinect_ids:
            mgr.start_configured_kinect_rig(fps=a.fps)
        else:
            for device_id in kinect_ids:
                mgr.start(device_id, fps=a.fps)
        for device_id in devices:
            if not device_id.startswith("kinect_"):
                mgr.start(device_id, fps=a.fps)
        rec = SceneRecorder(
            mgr,
            dataset=a.dataset,
            episodes_dir=None if a.dataset else a.episodes_dir,
            meta={"task": a.task, "demonstrator": a.demonstrator, "hand": a.hand},
        )
        ep = rec.record(a.seconds, fps=a.fps)
    finally:
        mgr.stop_all()
    print(ep.root)


def _cmd_extract(a) -> None:
    config = {"backend": a.backend, "hand": a.hand}
    print(_workflow_result("extract", _episode(a.episode),
                           {k: v for k, v in config.items() if v is not None}))


def _cmd_perceive(a) -> None:
    from viki.perception.run import PerceiveOpts, perceive_episode

    print(perceive_episode(
        _episode(a.episode),
        PerceiveOpts(
            profile=a.profile,
            hand=a.hand,
            build_cloud=a.build_cloud,
            cloud_stride=a.cloud_stride,
        ),
    ))


def _cmd_cloud(a) -> None:
    print(_workflow_result("cloud", _episode(a.episode), {}))


def _cmd_auto_prompts(a) -> None:
    from viki.perception import AutoPromptConfig, generate_auto_prompts

    cfg = AutoPromptConfig(
        frame=a.frame,
        object_count=a.objects,
        object_label=a.object_label,
        depth_stride=a.depth_stride,
        background_tolerance_mm=a.bg_tolerance_mm,
        min_object_saturation=a.min_saturation,
        max_object_extent_m=a.max_object_extent_mm / 1000.0,
    )
    print(generate_auto_prompts(
        _episode(a.episode),
        a.out,
        config=cfg,
    ))


def _cmd_segment(a) -> None:
    from viki.perception.scene import lift_segmented_episode, segment_episode

    def progress(**fields):
        camera = f" {fields['camera']}" if "camera" in fields else ""
        print(f"segment{camera}: {fields.get('frame', 0)}/{fields.get('total', 0)}")

    ep = _episode(a.episode)
    masks = segment_episode(
        ep,
        a.prompts,
        checkpoint=a.checkpoint,
        chunk_frames=a.chunk_frames,
        max_frames=a.max_frames,
        render_overlay=not a.no_overlay,
        report=progress,
    )
    print(f"masks: {masks}")
    if a.lift_3d:
        cloud = lift_segmented_episode(
            ep,
            masks,
            stride=a.depth_stride,
            voxel_m=a.voxel_m,
            report=progress,
        )
        print(f"semantic cloud: {cloud}")


def _cmd_segment_lift(a) -> None:
    from viki.perception.scene import lift_segmented_episode

    def progress(**fields):
        print(f"segment-lift: {fields.get('frame', 0)}/{fields.get('total', 0)}")

    ep = _episode(a.episode)
    masks = (
        Path(a.segmentation_dir)
        if a.segmentation_dir
        else ep.segmentation_dir
    )
    print(lift_segmented_episode(
        ep,
        masks,
        stride=a.depth_stride,
        voxel_m=a.voxel_m,
        report=progress,
    ))


def _cmd_object_model(a) -> None:
    from viki.perception.object_model import ObjectModelConfig
    from viki.perception.scene import build_object_models_episode

    def progress(**fields):
        print(
            f"{fields.get('stage', 'object-model')}: "
            f"{fields.get('frame', 0)}/{fields.get('total', 0)} "
            f"object={fields.get('object_id', '?')}"
        )

    ep = _episode(a.episode)
    segmentation = (
        Path(a.segmentation_dir)
        if a.segmentation_dir
        else ep.segmentation_dir
    )
    config = ObjectModelConfig(
        bootstrap_frames=a.bootstrap_frames,
        component_radius_m=a.component_radius_mm / 1000.0,
        inlier_distance_m=a.inlier_distance_mm / 1000.0,
    )
    print(build_object_models_episode(
        ep,
        segmentation,
        config=config,
        report=progress,
    ))


def _cmd_scene(a) -> None:
    from viki.perception.object_model import ObjectModelConfig
    from viki.perception.scene import ScenePerceptionOpts, scene_perception_episode

    def progress(**fields):
        camera = f" camera={fields['camera']}" if fields.get("camera") else ""
        obj = f" object={fields['object_id']}" if fields.get("object_id") else ""
        print(
            f"{fields.get('stage', 'scene')}: "
            f"{fields.get('frame', 0)}/{fields.get('total', 0)}{camera}{obj}"
        )

    opts = ScenePerceptionOpts(
        prompts=a.prompts,
        object_count=a.objects,
        object_label=a.object_label,
        checkpoint=a.checkpoint,
        chunk_frames=a.chunk_frames,
        render_overlay=not a.no_overlay,
        depth_stride=a.depth_stride,
        voxel_m=a.voxel_m,
        prompt_voxel_m=a.prompt_voxel_m,
        prompt_min_points=a.prompt_min_points,
        prompt_radius_m=a.prompt_radius_mm / 1000.0,
        prompt_min_object_mm=a.prompt_min_object_mm,
        prompt_frame_attempts=a.prompt_frame_attempts,
        object_model=ObjectModelConfig(
            bootstrap_frames=a.bootstrap_frames,
            component_radius_m=a.component_radius_mm / 1000.0,
            inlier_distance_m=a.inlier_distance_mm / 1000.0,
            pose_smoothing_window=a.pose_smoothing_window,
        ),
    )
    print(scene_perception_episode(
        _episode(a.episode), opts, force=a.force, report=progress,
    ))


def _cmd_prepare(a) -> None:
    print(_workflow_result("prepare", _episode(a.episode), {
        "window_length": a.window, "polyorder": a.polyorder, "profile": a.profile,
    }))


def _cmd_checkpoints(a) -> None:
    from viki.prepare.run import generate_stage_checkpoints

    outputs = generate_stage_checkpoints(
        _episode(a.episode), fusion_modes=tuple(a.fusion),
        window_length=a.window, polyorder=a.polyorder,
        interp_max_gap=a.interp_max_gap,
    )
    for mode, path in outputs.items():
        print(f"{mode}: {path}")


def _cmd_hand_fit(a) -> None:
    print(_workflow_result("hand_fit", _episode(a.episode), {}))


def _cmd_geometry_fit(a) -> None:
    from viki.perception.articulated import (
        ArticulatedConfig,
        generate_articulated_variants,
        install_articulated_overlay,
    )

    ep = _episode(a.episode)
    result = generate_articulated_variants(
        ep,
        cfg=ArticulatedConfig(source_profile=a.source_profile),
    )
    print(f"projected: {result['projected']}")
    print(f"optimized: {result['optimized']}")
    print(f"report: {result['report']}")
    if a.install_overlay:
        overlay = install_articulated_overlay(
            ep,
            cfg=ArticulatedConfig(source_profile=a.source_profile),
            variant=a.install_overlay,
        )
        print(f"active hand-fit overlay: {overlay['overlay']} -> {overlay['path']}")


def _retarget_options(a) -> dict:
    """Legacy robot/gripper options explicitly supplied on the command line."""
    return {
        key: value
        for key, value in {
            "gripper": a.gripper,
            "target_position_anchor": a.target_anchor,
            "pose_source": a.pose_source,
            "base_position": a.base_position,
            "base_rpy_deg": a.base_rpy_deg,
            "reference_policy": a.reference_policy,
            "table_plane_z_m": a.table_plane_z_m,
            "approach_sec": a.approach_sec,
            "velocity_limit_scale": a.velocity_limit_scale,
            "hand_to_ee_rpy_deg": a.hand_to_ee_rpy_deg,
            "adapter_translation_mm": a.adapter_offset_mm,
            "adapter_rpy_deg": a.adapter_rpy_deg,
            "adapter_radius_mm": a.adapter_radius_mm,
            "sequential_baseline": a.sequential_baseline,
            "collision_workers": a.collision_workers,
            "object_grasp": a.object_grasp,
            "object_cube_side_mm": a.object_cube_side_mm,
            "object_track_path": a.object_track_path,
            "object_id": a.object_id,
            "object_contact_overlap_mm": a.object_contact_overlap_mm,
            "object_insertion_depth_mm": a.object_insertion_depth_mm,
        }.items()
        if value is not None
    }


def _cmd_retarget(a) -> None:
    import json
    from viki.retarget import retarget_method_info

    method = a.method
    options = _retarget_options(a)
    articulated = method not in (None, "default")
    if a.config_json is not None and not articulated:
        raise SystemExit(
            "--config-json selects an articulated method; pass "
            "--method <articulated> (legacy 'default' uses --robot/--gripper)")
    if method not in (None, "default") and not a.config_json:
        raise SystemExit(f"--method {method} requires --config-json")
    if articulated and options:
        # One explicit parser: a method either takes its JSON config or the
        # legacy robot options, never a silent merge of both.
        raise SystemExit(
            f"--method {method} cannot be combined with legacy robot options: "
            f"{', '.join(sorted(options))}")
    ep = _episode(a.episode)
    if not articulated:
        config = {"robot": a.robot, "options": options, "plan_id": a.plan}
        if a.enqueue:
            job = _enqueue_operation("default_retarget", ep, config,
                                     plan_id=a.plan, queue=a.queue)
            print(json.dumps(_job_envelope(job), indent=2, sort_keys=True, default=str))
        else:
            print(_workflow_result("default_retarget", ep, config))
        return
    info = retarget_method_info(method)
    config = _offline_config(a.config_json)
    declared = config.get("method")
    if declared is not None and declared != method:
        raise SystemExit(
            f"--config-json declares method {declared!r}, not --method {method!r}")
    config["method"] = method
    if a.plan is None:
        raise SystemExit(f"--method {method} requires --plan")
    request = _normalized_request("articulated_retarget", ep, config,
                                  plan_id=a.plan, lane=info.lane)
    if a.enqueue:
        job = _enqueue_operation("articulated_retarget", ep, config,
                                 plan_id=a.plan, queue=a.queue)
        print(json.dumps(_job_envelope(job), indent=2, sort_keys=True, default=str))
        return
    from viki.workflows import execute_operation
    result = execute_operation(request)
    print(json.dumps({"fingerprint": request["fingerprint"], "kind": request["kind"],
                      "lane": request["lane"], "result": result},
                     indent=2, sort_keys=True, default=str))


def _cmd_import_control(a) -> None:
    from viki.retarget import import_control_episode

    print(import_control_episode(
        _episode(a.episode),
        control_path=a.control,
        report_path=a.report,
        urdf_path=a.urdf,
        plan_id=a.plan,
        expected_control_sha256=a.sha256,
        human_pose_source=a.human_pose_source,
    ))


def _cmd_object_relative(a) -> None:
    print(_workflow_result("object_relative", _episode(a.episode),
                           {"plan_id": a.plan}))


def _cmd_replay(a) -> None:
    print(_workflow_result("replay", _episode(a.episode),
                           {"driver": "dryrun", "plan_id": a.plan}))


def _cmd_offline(a) -> None:
    import json

    config = _offline_config(a.config_json)
    ep = _episode(a.episode)
    if a.enqueue:
        job = _enqueue_operation(a.operation, ep, config,
                                 plan_id=a.plan, queue=a.queue)
        envelope = _job_envelope(job)
    else:
        request = _normalized_request(a.operation, ep, config, plan_id=a.plan)
        from viki.workflows import execute_operation
        envelope = {"fingerprint": request["fingerprint"],
                    "kind": request["kind"], "lane": request["lane"],
                    "result": execute_operation(request)}
    print(json.dumps(envelope, indent=2, sort_keys=True, default=str))


def _cmd_offline_worker(a) -> None:
    import signal
    import threading
    from viki.jobs import OfflineJobStore

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    OfflineJobStore(_offline_queue(a.queue)).work(
        lane=a.lane, once=a.once, stop=stop)


def _cmd_offline_jobs(a) -> None:
    import json
    from viki.jobs import OfflineJobStore

    store = OfflineJobStore(_offline_queue(a.queue))
    action = a.action
    if action == "list":
        jobs = store.list(a.episode)
        if a.lane is not None:
            from viki.jobs import job_lane
            jobs = [job for job in jobs if job_lane(job) == a.lane]
        if a.state is not None:
            jobs = [job for job in jobs if job.get("state") == a.state]
        result = jobs
    elif action == "get":
        result = store.get(a.job_id)
    elif action == "cancel":
        result = store.cancel(a.job_id)
    else:
        result = store.retry(a.job_id)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


def _cmd_plans(a) -> None:
    import json
    from viki.retarget import list_plans, select_plan
    ep = _episode(a.episode)
    if a.select:
        select_plan(ep, a.select)
    print(json.dumps(list_plans(ep), indent=2))


def _cmd_runs(a) -> None:
    import json
    from viki.runs import list_runs
    print(json.dumps(list_runs(_episode(a.episode)), indent=2))


def _cmd_label(a) -> None:
    from viki.contracts import EpisodeLabels
    from viki.labeling import load_labels, save_labels

    ep = _episode(a.episode)
    labels = load_labels(ep)
    if a.task is not None:
        labels = EpisodeLabels(
            task=a.task, hand=a.hand or labels.hand,
            segments=labels.segments, outcome=a.outcome or labels.outcome,
            notes=labels.notes,
        )
        save_labels(ep, labels)
    print(labels)


def _cmd_export(a) -> None:
    if a.format == "lerobot":
        from viki.export import export_dataset

        print(export_dataset(a.episodes, a.out, fps=a.fps, plan_id=a.plan))
    else:
        from viki.export import export_trajectories

        print(export_trajectories(a.episodes, a.out, name=a.name, plan_id=a.plan,
                                  synthesis_run_id=a.synthesis_run))


def _cmd_viz(a) -> None:
    from viki.render.skeleton3d import render_episode_figure

    ep = _episode(a.episode)
    fig = render_episode_figure(ep, stage=a.stage)
    out = a.out or str(ep.root / f"viz-{a.stage}.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(out)


def _cmd_verify_fixture(a) -> int:
    import json
    from viki.benchmark import verify_fixture
    report = verify_fixture(a.manifest, root=a.root)
    print(json.dumps(report.as_dict(), indent=2))
    return 0 if report.ok else 1


def _cmd_hocap_import(a) -> None:
    from viki.benchmark.hocap import import_sequence, render_report

    result = import_sequence(
        a.hocap_root,
        a.subject,
        a.sequence,
        out_root=a.out,
        cameras=a.cameras,
        fps=a.fps,
        max_frames=a.max_frames,
        overwrite=a.force,
        viki_episode_dir=a.viki_ref,
        run_backend_check=a.backend_check,
        run_pipeline_check=a.pipeline_check,
        depth_frame=a.depth_frame,
    )
    if result.skipped and not result.acceptance:
        print(f"SKIPPED {a.subject}/{a.sequence}: {result.skipped[0]['reason']}")
        return
    print(result.summary())
    report_path = result.episode_dir / "hocap_import.md"
    render_report([result], out_path=report_path)
    print(f"report: {report_path}")
    if a.report:
        print(f"report: {render_report([result], out_path=a.report)}")


def _cmd_hocap_evaluate(a) -> None:
    import json

    from viki import benchmark

    from viki.perception.profiles import HOCAP_STABLE_FUSED_HAND_V4

    result = benchmark.evaluate_episode(
        a.episode,
        expected_profile=None if a.allow_legacy_landmarks else HOCAP_STABLE_FUSED_HAND_V4,
    )
    payload = json.dumps(result, indent=2)
    if a.out:
        output = Path(a.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n")
    print(payload)


def _cmd_run(a) -> None:
    from viki.perception.extract import extract_episode
    from viki.perception.profiles import DEFAULT_PERCEPTION_PROFILE
    from viki.prepare.run import prepare_episode
    from viki.retarget import config_from_options, retarget_episode

    ep = _episode(a.episode)
    retarget_options = {} if a.object_grasp is None else {"object_grasp": a.object_grasp}
    scene_requested = a.scene_objects > 0 or a.scene_prompts is not None
    if config_from_options(a.robot, retarget_options).object_grasp and not ep.object_models_npz.is_file():
        if not scene_requested:
            raise ValueError(
                "cube-aware retarget needs a manipulated_object scene: supply "
                "--scene-prompts, run 'viki scene' first, or opt out with --no-object-grasp"
            )
        if a.scene_prompts is None and (
            a.scene_objects != 1 or a.scene_object_label != "manipulated_object"
        ):
            raise ValueError(
                "automatic cube-aware scene needs exactly one object labelled "
                "manipulated_object; use --scene-objects 1 --scene-object-label "
                "manipulated_object, or supply a curated --scene-prompts manifest"
            )
    steps = [
        ("extract", lambda: extract_episode(ep, backend=a.backend)),
        ("prepare", lambda: prepare_episode(ep, profile=DEFAULT_PERCEPTION_PROFILE)),
    ]
    def matches(fn, **kwargs):
        check = getattr(fn, "is_current", None)
        return check(ep, **kwargs) if check else False

    checks = {
        "extract": lambda: matches(extract_episode, backend=a.backend),
        "prepare": lambda: matches(prepare_episode, profile=DEFAULT_PERCEPTION_PROFILE),
        "retarget": lambda: matches(retarget_episode, robot=a.robot, options=retarget_options, plan_id=a.plan),
    }
    if a.scene_objects > 0 or a.scene_prompts is not None:
        from viki.perception.scene import ScenePerceptionOpts, scene_perception_episode

        scene_options = ScenePerceptionOpts(
            prompts=a.scene_prompts,
            object_count=max(1, a.scene_objects),
            object_label=a.scene_object_label,
            checkpoint=a.scene_checkpoint,
            chunk_frames=a.scene_chunk_frames,
        )
        steps.append((
            "scene",
            lambda: scene_perception_episode(ep, scene_options, force=a.force),
        ))
    steps.extend([
        ("retarget", lambda: retarget_episode(ep, robot=a.robot, options=retarget_options, plan_id=a.plan)),
    ])
    if a.scene_objects > 0 or a.scene_prompts is not None:
        from viki.object_centric import build_object_relative_episode

        steps.append(("object_relative", lambda: build_object_relative_episode(ep, plan_id=a.plan)))
        checks["object_relative"] = lambda: matches(build_object_relative_episode, plan_id=a.plan)
    for name, fn in steps:
        # The scene branch owns its resumable stages and validates their
        # artifacts internally; there is intentionally no synthetic `scene`
        # completion bit that could mask a missing segment or object model.
        if name in checks and not a.force and checks[name]():
            if name == "retarget":
                from viki.retarget import select_plan
                cfg = config_from_options(a.robot, retarget_options)
                select_plan(ep, a.plan or f"{cfg.robot}-{cfg.gripper}")
            print(f"= {name}: matching inputs/configuration, skipping")
            continue
        print(f"→ {name}")
        print(f"  {fn()}")
    print("label + export are manual: viki label <ep> …  then  viki export …")


# ─────────────────────────────── parser ────────────────────────────────


def _cmd_scene_inspect(a):
    import json
    from viki.perception import inspect_recording
    print(json.dumps(inspect_recording(_episode(a.episode)), indent=2))


def _cmd_scene_prepare(a):
    import json
    from viki.contracts import ScenePreparationConfig
    from viki.reconstruction import prepare_scene_inputs
    cfg = ScenePreparationConfig(max_frames=a.max_frames, max_width=a.max_width,
                                 point_stride=a.point_stride, voxel_m=a.voxel_m,
                                 max_points=a.max_points, cameras=tuple(a.cameras or ()), seed_every=a.seed_every)
    if a.enqueue:
        from viki.config import load
        from viki.synthesis import SceneJobStore
        result = SceneJobStore(load().SCENE_JOBS_DIR).submit_prepare(_episode(a.episode), cfg, force=a.force)
    else:
        result = prepare_scene_inputs(_episode(a.episode), cfg, force=a.force,
                    report=lambda **v: print(v, file=sys.stderr))
    print(json.dumps(result, indent=2))


def _cmd_camera_plate(a):
    import json
    from pathlib import Path
    from viki.reconstruction import CameraPlateConfig, PersonMaskRevision, prepare_camera_plate
    meshes = []
    for item in a.object_mesh or []:
        name, _, path = item.partition('=')
        if not name or not path:
            raise SystemExit('--object-mesh must be ID=PATH')
        meshes.append((name, Path(path)))
    config = CameraPlateConfig(
        camera_id=a.camera, camera_masks_run=a.masks_run,
        camera_episode=Path(a.camera_episode) if a.camera_episode else None,
        person_ids=tuple(a.person_ids) if a.person_ids else None,
        additional_person_masks=tuple(PersonMaskRevision(run)
                                      for run in a.person_mask_run or ()),
        object_meshes=tuple(meshes),
        object_tracks=Path(a.object_tracks) if a.object_tracks else None,
        object_ids=tuple(a.object_ids or ()),
        object_track_provenance=(json.loads(a.object_provenance)
                                 if a.object_provenance else None),
        object_hull_dilation_px=a.object_hull_dilation,
        person_mask_dilation_px=a.person_dilation, max_width=a.max_width,
        depth_sample_frames=tuple(a.depth_frames or ()))
    result = prepare_camera_plate(_episode(a.episode), config,
                                  report=lambda **v: print(json.dumps(v), file=sys.stderr))
    value = result._asdict() if hasattr(result, "_asdict") else dict(result)
    print(json.dumps(value, indent=2, default=str))


def _cmd_scene_worker(a):
    # Compatibility alias: the GPU lane of the shared offline worker.
    a.lane = "gpu"
    _cmd_offline_worker(a)


def _cmd_scene_runs(a):
    import json
    from viki.reconstruction import list_reconstructions, list_object_assets
    from viki.synthesis import list_scene_recipes
    ep = _episode(a.episode)
    print(json.dumps({"reconstruction": list_reconstructions(ep), "objects":list_object_assets(ep),
                      "recipes": list_scene_recipes(ep)}, indent=2))


def _cmd_scene_recipe(a):
    import json
    from viki.synthesis import save_scene_recipe
    cameras = json.loads(Path(a.cameras_json).read_text()) if a.cameras_json else None
    print(json.dumps(save_scene_recipe(_episode(a.episode), a.reconstruction,
                     cameras=cameras, exposure_ev=a.exposure_ev,plan_id=a.plan,object_run_id=a.object_run), indent=2))


def _cmd_scene_evaluate(a):
    import json
    from viki.reconstruction import evaluate_gaussian_scene
    ep,test=_episode(a.episode),_episode(a.evaluation_episode)
    if a.enqueue:
        from viki.synthesis import SceneJobStore
        from viki.config import load
        result=SceneJobStore(load().SCENE_JOBS_DIR).submit_evaluate(ep,a.source_run,test,evaluation_role=a.evaluation_role)
    else:
        result=evaluate_gaussian_scene(ep,a.source_run,test,evaluation_role=a.evaluation_role,report=lambda **v:print(v,file=sys.stderr))
    print(json.dumps(result,indent=2))


def _cmd_retarget_shadow(a):
    from viki.retarget import retarget_shadow_episode
    print(retarget_shadow_episode(_episode(a.episode),seed_plan=a.seed_plan,plan_id=a.plan,resume_run_id=a.resume_run,coarse_stride=a.coarse_stride,fingers_from_plan=a.fingers_from_plan,
          report=lambda **v:print(v,file=sys.stderr)))


def _cmd_scene_clean(a):
    import json
    from viki.contracts import SceneCleaningConfig
    from viki.reconstruction import clean_scene_inputs
    cfg = SceneCleaningConfig(person_threshold=a.person_threshold,motion_depth_m=a.motion_depth_m,
                               dilate_px=a.dilate_px,generated_rgb_weight=a.generated_rgb_weight,inpaint_backend=a.inpaint_backend,
                               object_run_id=a.object_run,semantic_objects=not a.keep_static_objects,
                               person_backend=a.person_backend,seed_max_points=a.seed_max_points,seed_every=a.seed_every)
    ep = _episode(a.episode)
    if a.enqueue:
        from viki.synthesis import SceneJobStore
        from viki.config import load
        result = SceneJobStore(load().SCENE_JOBS_DIR).submit_clean(ep,a.source_run,cfg)
    else:
        result = clean_scene_inputs(ep,a.source_run,cfg,report=lambda **v: print(v,file=sys.stderr))
    print(json.dumps(result,indent=2))


def _cmd_scene_objects(a):
    import json
    from viki.contracts import ObjectAssetConfig
    from viki.reconstruction import build_scene_objects
    cfg=ObjectAssetConfig(object_id=a.object_id,support_distance_m=a.support_distance_m,
                         voxel_m=a.voxel_m,min_confidence=a.min_confidence,min_frame_support=a.min_frame_support,
                         max_edge_m=a.max_edge_m,max_points=a.max_points)
    ep=_episode(a.episode)
    if a.enqueue:
        from viki.synthesis import SceneJobStore
        from viki.config import load
        result=SceneJobStore(load().SCENE_JOBS_DIR).submit_objects(ep,a.source_run,cfg)
    else:
        result=build_scene_objects(ep,a.source_run,cfg,report=lambda **v:print(v,file=sys.stderr))
    print(json.dumps(result,indent=2))


def _cmd_scene_train(a):
    import json
    from viki.contracts import GaussianTrainingConfig
    from viki.reconstruction import train_gaussian_scene
    cfg = GaussianTrainingConfig(iterations=a.iterations,max_gaussians=a.max_gaussians,
          depth_weight=a.depth_weight,normal_weight=a.normal_weight,sh_degree=a.sh_degree,
          seed=a.seed,checkpoint_every=a.checkpoint_every,adaptive=a.adaptive,gpu_memory_fraction=a.gpu_memory_fraction,geometry_anchor_weight=a.geometry_anchor_weight,anchor_sigma_m=a.anchor_sigma_m,backend=a.backend,
          distortion_weight=a.distortion_weight,surface_normal_weight=a.surface_normal_weight)
    ep = _episode(a.episode)
    if a.enqueue:
        from viki.synthesis import SceneJobStore
        from viki.config import load
        result = SceneJobStore(load().SCENE_JOBS_DIR).submit_train(ep,a.source_run,cfg,resume_run_id=a.resume_run)
    else:
        result = train_gaussian_scene(ep,a.source_run,cfg,report=lambda **v: print(v,file=sys.stderr),resume_run_id=a.resume_run)
    print(json.dumps(result,indent=2))


def _cmd_scene_background(a):
    import json
    from viki.synthesis import restore_camera_background
    result = restore_camera_background(_episode(a.episode), a.layers, a.backend,
        initial_background_run=a.initial_background_run, edit_mask=a.edit_mask,
        report=lambda **v: print(v, file=sys.stderr))
    print(json.dumps(result, indent=2))


def _cmd_scene_render_robot(a):
    import json
    from viki.synthesis import render_camera_robot
    bounds = json.loads(Path(a.table_bounds_json).read_text()) if a.table_bounds_json else None
    result = render_camera_robot(_episode(a.episode), a.layers, a.plan, frames=a.frames,
        table_bounds=bounds, report=lambda **v: print(v, file=sys.stderr))
    print(json.dumps(result, indent=2))


def _cmd_scene_render_objects(a):
    import json
    from viki.synthesis import render_camera_objects
    result=render_camera_objects(_episode(a.episode),a.layers,a.assets_json,frames=a.frames,
        report=lambda **v:print(v,file=sys.stderr))
    print(json.dumps(result,indent=2))


def _cmd_scene_compose(a):
    import json
    from viki.synthesis import compose_camera_video
    result = compose_camera_video(_episode(a.episode), a.layers, a.robot_run,
        json.loads(Path(a.backgrounds_json).read_text()), object_run_id=a.object_run,
        report=lambda **v: print(v, file=sys.stderr))
    print(json.dumps(result, indent=2))


def _retarget_help() -> str:
    from viki.retarget import list_retarget_methods
    lines = ["retarget methods (method  lane  status):"]
    for info in list_retarget_methods():
        lines.append(f"  {info.method:<24} {info.lane:<4} {info.status:<12} {info.description}")
    lines.append("Articulated methods require --plan and a --config-json; legacy 'default'")
    lines.append("keeps --robot/--gripper and its persisted defaults unchanged.")
    return "\n".join(lines)


def _offline_help() -> str:
    from viki.workflows import list_capabilities
    lines = ["implemented operations (kind  lane  status):"]
    for cap in list_capabilities():
        flag = " [experimental]" if cap.status == "experimental" else ""
        lines.append(f"  {cap.kind:<22} {cap.lane:<4} {cap.status:<12}{flag} {cap.description}")
    lines.append("Direct runs and --enqueue share one normalized request fingerprint.")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    from viki.retarget import list_retarget_methods
    from viki.workflows import list_capabilities
    from viki.perception.profiles import (
        CLEAN_LANDMARKS_V1,
        DEFAULT_PERCEPTION_PROFILE,
        FUSED_HAND_NO_EXTRAP_V1,
        FUSED_HAND_REPROJ8_V1,
        FUSED_HAND_REPROJ16_V1,
        STABLE_FUSED_HAND_V1,
        STABLE_FUSED_HAND_V2,
        STABLE_FUSED_HAND_V2_1,
        STABLE_FUSED_HAND_V3,
        STABLE_FUSED_HAND_V4,
    )

    p = argparse.ArgumentParser(prog="viki", description=__doc__.splitlines()[3])
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("record", help="record a synced RGB-D scene into a new episode")
    pr.add_argument("--seconds", type=float, default=10.0)
    pr.add_argument("--fps", type=int, default=15)
    pr.add_argument("--task", default="")
    pr.add_argument("--demonstrator", default="")
    pr.add_argument("--hand", default="right", choices=["left", "right"])
    pr.add_argument("--cameras", nargs="*", help="device ids (default: all detected)")
    pr.add_argument("--dataset", default=None, help="dataset folder under data/datasets/")
    pr.add_argument("--episodes-dir", default="data/episodes")
    pr.set_defaults(func=_cmd_record)

    pe = sub.add_parser("extract", help="raw/ -> rec.npz")
    pe.add_argument("episode")
    pe.add_argument("--backend", default=None, help="pose backend (default: config)")
    pe.add_argument("--hand", default="right", choices=["left", "right"])
    pe.set_defaults(func=_cmd_extract)

    pper = sub.add_parser(
        "perceive",
        help="raw/ -> reproducible baseline rec.npz + joints3d.npz + cln.npz",
    )
    pper.add_argument("episode")
    pper.add_argument(
        "--profile",
        choices=[
            FUSED_HAND_NO_EXTRAP_V1,
            FUSED_HAND_REPROJ8_V1,
            FUSED_HAND_REPROJ16_V1,
            STABLE_FUSED_HAND_V4,
            STABLE_FUSED_HAND_V3,
            STABLE_FUSED_HAND_V2_1,
            STABLE_FUSED_HAND_V2,
            STABLE_FUSED_HAND_V1,
            CLEAN_LANDMARKS_V1,
        ],
        default=DEFAULT_PERCEPTION_PROFILE,
    )
    pper.add_argument("--hand", default="right", choices=["left", "right"])
    pper.add_argument("--build-cloud", action="store_true")
    pper.add_argument("--cloud-stride", type=int, default=1)
    pper.set_defaults(func=_cmd_perceive)

    pc = sub.add_parser("cloud", help="raw/ -> cloud/ (per-frame coloured point cloud)")
    pc.add_argument("episode")
    pc.set_defaults(func=_cmd_cloud)

    pap = sub.add_parser(
        "auto-prompts",
        help="calibrated background foreground -> automatic SAM prompt proposals",
    )
    pap.add_argument("episode")
    pap.add_argument("--out", default=None, help="output prompt JSON")
    pap.add_argument("--frame", type=int, default=0)
    pap.add_argument("--objects", type=int, default=3)
    pap.add_argument(
        "--object-label",
        choices=["manipulated_object", "other_object", "other_dynamic"],
        default="other_dynamic",
    )
    pap.add_argument("--depth-stride", type=int, default=2)
    pap.add_argument("--bg-tolerance-mm", type=float, default=50.0)
    pap.add_argument("--min-saturation", type=float, default=0.25)
    pap.add_argument("--max-object-extent-mm", type=float, default=250.0)
    pap.set_defaults(func=_cmd_auto_prompts)

    ps = sub.add_parser(
        "segment",
        help="experimental prompted SAM 2.1 masks and optional RGB-D lift",
    )
    ps.add_argument("episode")
    ps.add_argument("--prompts", required=True, help="viki_sam2_prompts_v1 JSON")
    ps.add_argument(
        "--checkpoint",
        default="models/sam2/sam2.1_hiera_small.pt",
    )
    ps.add_argument("--chunk-frames", type=int, default=100)
    ps.add_argument("--max-frames", type=int, default=None)
    ps.add_argument("--no-overlay", action="store_true")
    ps.add_argument("--lift-3d", action="store_true")
    ps.add_argument("--depth-stride", type=int, default=2)
    ps.add_argument("--voxel-m", type=float, default=0.004)
    ps.set_defaults(func=_cmd_segment)

    psl = sub.add_parser(
        "segment-lift",
        help="existing SAM masks -> calibrated semantic 3-D cloud",
    )
    psl.add_argument("episode")
    psl.add_argument("--segmentation-dir", default=None)
    psl.add_argument("--depth-stride", type=int, default=2)
    psl.add_argument("--voxel-m", type=float, default=0.004)
    psl.set_defaults(func=_cmd_segment_lift)

    pom = sub.add_parser(
        "object-model",
        help="experimental semantic cloud -> compact rigid object models",
    )
    pom.add_argument("episode")
    pom.add_argument("--segmentation-dir", default=None)
    pom.add_argument("--bootstrap-frames", type=int, default=60)
    pom.add_argument("--component-radius-mm", type=float, default=12.0)
    pom.add_argument("--inlier-distance-mm", type=float, default=12.0)
    pom.set_defaults(func=_cmd_object_model)

    pscene = sub.add_parser(
        "scene",
        help="scene RGB-D -> prompts -> SAM masks -> semantic cloud -> object models",
    )
    pscene.add_argument("episode")
    pscene.add_argument("--prompts", default=None, help="prompt JSON; default: derive from background")
    pscene.add_argument("--objects", type=int, default=1, help="non-operator objects for auto prompts")
    pscene.add_argument(
        "--object-label",
        choices=["manipulated_object", "other_object", "other_dynamic"],
        default="other_dynamic",
    )
    pscene.add_argument("--checkpoint", default="models/sam2/sam2.1_hiera_small.pt")
    pscene.add_argument("--chunk-frames", type=int, default=100)
    pscene.add_argument("--no-overlay", action="store_true")
    pscene.add_argument("--depth-stride", type=int, default=2)
    pscene.add_argument("--voxel-m", type=float, default=0.004,
                        help="semantic-cloud voxel")
    pscene.add_argument("--prompt-voxel-m", type=float, default=0.006,
                        help="auto-prompt clustering grid; the smallest promptable "
                             "object scales with it (40 mm cube needs ~0.003)")
    pscene.add_argument("--prompt-min-points", type=int, default=100,
                        help="auto-prompt: minimum voxels for a component")
    pscene.add_argument("--prompt-radius-mm", type=float, default=18.0,
                        help="auto-prompt: connectivity radius")
    pscene.add_argument("--prompt-min-object-mm", type=float, default=30.0,
                        help="smallest object to prompt; tightens the clustering grid")
    pscene.add_argument("--prompt-frame-attempts", type=int, default=6,
                        help="seed frames to try before giving up (1 = frame 0 only)")
    pscene.add_argument("--bootstrap-frames", type=int, default=60)
    pscene.add_argument("--component-radius-mm", type=float, default=12.0)
    pscene.add_argument("--inlier-distance-mm", type=float, default=12.0)
    pscene.add_argument("--pose-smoothing-window", type=int, default=15,
                        help="frames of non-causal pose smoothing; <=1 disables")
    pscene.add_argument("--force", action="store_true", help="rebuild completed scene stages")
    pscene.set_defaults(func=_cmd_scene)

    phf = sub.add_parser("hand-fit", help="batch-fit a capsule hand trajectory and append hand_fit_* to cln.npz")
    phf.add_argument("episode")
    phf.set_defaults(func=_cmd_hand_fit)

    pgf = sub.add_parser(
        "geometry-fit",
        help="build non-destructive landmark-only articulated hand variants",
    )
    pgf.add_argument("episode")
    pgf.add_argument(
        "--source-profile",
        default=CLEAN_LANDMARKS_V1,
        choices=[
            CLEAN_LANDMARKS_V1,
            FUSED_HAND_NO_EXTRAP_V1,
            STABLE_FUSED_HAND_V4,
            STABLE_FUSED_HAND_V3,
            STABLE_FUSED_HAND_V2_1,
            STABLE_FUSED_HAND_V2,
            STABLE_FUSED_HAND_V1,
        ],
        help="protected baseline used as immutable input",
    )
    pgf.add_argument(
        "--install-overlay",
        nargs="?",
        const="optimized",
        choices=["projected", "optimized"],
        help="also attach the candidate to active cln.npz for fused/hand-fit overlay",
    )
    pgf.set_defaults(func=_cmd_geometry_fit)

    pp = sub.add_parser("prepare", help="rec.npz -> cln.npz")
    pp.add_argument("episode")
    pp.add_argument("--window", type=int, default=7)
    pp.add_argument("--polyorder", type=int, default=2)
    pp.add_argument(
        "--profile",
        choices=[
            FUSED_HAND_NO_EXTRAP_V1,
            FUSED_HAND_REPROJ8_V1,
            FUSED_HAND_REPROJ16_V1,
            STABLE_FUSED_HAND_V4,
            STABLE_FUSED_HAND_V3,
            STABLE_FUSED_HAND_V2_1,
            STABLE_FUSED_HAND_V2,
            STABLE_FUSED_HAND_V1,
            CLEAN_LANDMARKS_V1,
        ],
        default=DEFAULT_PERCEPTION_PROFILE,
        help="locked reproducible recipe (overrides fusion/gap/SG/hand-fit config)",
    )
    pp.set_defaults(func=_cmd_prepare)

    pcp = sub.add_parser(
        "checkpoints",
        help="save non-destructive observed/filled/smoothed A/B prepare variants",
    )
    pcp.add_argument("episode")
    pcp.add_argument(
        "--fusion", nargs="+", default=["triangulate", "xyz_mean"],
        choices=["triangulate", "xyz_mean"],
    )
    pcp.add_argument("--interp-max-gap", type=int, default=None)
    pcp.add_argument("--window", type=int, default=7)
    pcp.add_argument("--polyorder", type=int, default=2)
    pcp.set_defaults(func=_cmd_checkpoints)

    pt = sub.add_parser(
        "retarget",
        help="cln.npz -> plan.h5 (legacy robot options or an articulated --method)",
        epilog=_retarget_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    pt.add_argument("episode")
    pt.add_argument("--plan", default=None, help="plan name (default: robot-gripper); each run is retained")
    pt.add_argument(
        "--method",
        choices=[info.method for info in list_retarget_methods()],
        default=None,
        help="'default' keeps the legacy robot options; experimental methods need --config-json",
    )
    pt.add_argument(
        "--config-json",
        default=None,
        help="articulated retarget config JSON (method field optional; conflicts rejected)",
    )
    pt.add_argument("--robot", default=None)
    pt.add_argument("--gripper", default=None)
    pt.add_argument("--pose-source", choices=["landmarks", "hand_fit"], default=None)
    pt.add_argument(
        "--target-anchor",
        choices=["pinch_center", "wrist"],
        default=None,
    )
    pt.add_argument("--base-position", nargs=3, type=float, default=None)
    pt.add_argument("--base-rpy-deg", nargs=3, type=float, default=None)
    pt.add_argument("--reference-policy", choices=["robot_home", "zero"], default=None)
    pt.add_argument("--table-plane-z-m", type=float, default=None)
    pt.add_argument("--approach-sec", type=float, default=None)
    pt.add_argument(
        "--velocity-limit-scale", type=float, default=None,
        help="offline diagnostic multiplier for URDF joint-speed limits (1–5; >1 is not hardware-ready)",
    )
    pt.add_argument("--adapter-offset-mm", nargs=3, type=float, default=None)
    pt.add_argument("--adapter-rpy-deg", nargs=3, type=float, default=None)
    pt.add_argument("--hand-to-ee-rpy-deg", nargs=3, type=float, default=None)
    pt.add_argument("--adapter-radius-mm", type=float, default=None)
    pt.add_argument("--object-grasp", action=argparse.BooleanOptionalAction, default=None)
    pt.add_argument("--object-cube-side-mm", type=float, default=None)
    pt.add_argument("--object-track-path", default=None)
    pt.add_argument("--object-id", type=int, default=None)
    pt.add_argument("--object-contact-overlap-mm", type=float, default=None)
    pt.add_argument("--object-insertion-depth-mm", type=float, default=None)
    pt.add_argument(
        "--sequential-baseline",
        action="store_true",
        default=None,
        help="also archive frame-wise IK + post-hoc smoothing for comparison",
    )
    pt.add_argument("--collision-workers",type=int,default=None,help="offline exact collision sweep processes (default: config, 1)")
    pt.add_argument("--enqueue", action="store_true", help="submit to the shared offline queue")
    pt.add_argument("--queue", help="queue directory (default: config SCENE_JOBS_DIR)")
    pt.set_defaults(func=_cmd_retarget)

    pic = sub.add_parser(
        "import-control",
        help="import an externally verified control as a named plan (no new solve)",
    )
    pic.add_argument("episode")
    pic.add_argument("--control", required=True, help="saved control .npz")
    pic.add_argument("--report", required=True, help="external acceptance .json report")
    pic.add_argument("--urdf", required=True, help="complete vendor .urdf used by the control")
    pic.add_argument("--plan", required=True, help="named plan to register on success")
    pic.add_argument(
        "--sha256", required=True,
        help="caller's expected SHA-256 of the control file",
    )
    pic.add_argument(
        "--human-pose-source", choices=["unknown", "hand_fit", "landmarks"],
        default="unknown",
        help="declared source of the human track; unknown is not relabelled hand_fit",
    )
    pic.set_defaults(func=_cmd_import_control)

    por = sub.add_parser(
        "object-relative",
        help="object models + cln.npz + plan.h5 -> object-relative hand/TCP tracks",
    )
    por.add_argument("episode")
    por.add_argument("--plan", default=None, help="plan name or run ID; default: selected plan")
    por.set_defaults(func=_cmd_object_relative)

    prp = sub.add_parser("replay", help="optional offline plan dry-run -> replay.h5")
    prp.add_argument("episode")
    prp.add_argument("--plan", default=None, help="plan name or run ID; default: selected plan")
    prp.set_defaults(func=_cmd_replay)

    plans = sub.add_parser("plans", help="list plan history or select a plan")
    plans.add_argument("episode")
    plans.add_argument("--select", default=None, help="plan name or historical run ID")
    plans.set_defaults(func=_cmd_plans)
    runs = sub.add_parser("runs", help="list stage runs and freshness")
    runs.add_argument("episode")
    runs.set_defaults(func=_cmd_runs)

    pl = sub.add_parser("label", help="get/set episode labels")
    pl.add_argument("episode")
    pl.add_argument("--task", default=None)
    pl.add_argument("--hand", default=None, choices=["left", "right"])
    pl.add_argument("--outcome", default=None, choices=["good", "bad", "unrated"])
    pl.set_defaults(func=_cmd_label)

    px = sub.add_parser("export", help="retargeted episodes -> a dataset")
    px.add_argument("episodes", nargs="+")
    px.add_argument("--out", required=True)
    px.add_argument(
        "--format", choices=["trajectory", "lerobot"], default="trajectory",
        help="trajectory: self-contained npz bundle, no optional deps (default). "
             "lerobot: policy-training dataset with video; needs viki[export] and "
             "labelled episodes with an accepted offline dry-run",
    )
    px.add_argument("--name", default=None, help="dataset name in the manifest")
    px.add_argument("--plan", default=None, help="plan name or run ID for each episode; default: selected")
    px.add_argument("--synthesis-run", default=None,
                    help="completed scene_render run ID whose calibrated RGB assets are bundled (one episode)")
    px.add_argument("--fps", type=int, default=15, help="lerobot format only")
    px.set_defaults(func=_cmd_export)

    pv = sub.add_parser("viz", help="headless 3-D figure of an episode (rec|cln)")
    pv.add_argument("episode")
    pv.add_argument("--stage", default="cln", choices=["rec", "cln"])
    pv.add_argument("--out", default=None, help="PNG path (default: <episode>/viz-<stage>.png)")
    pv.set_defaults(func=_cmd_viz)

    phc = sub.add_parser("hocap-import", help="import a multi-view HO-Cap sequence")
    phc.add_argument("hocap_root")
    phc.add_argument("--subject", required=True)
    phc.add_argument("--sequence", required=True)
    phc.add_argument("--cameras", nargs="+", metavar="CAM")
    phc.add_argument("--out", default="data/datasets/hocap")
    phc.add_argument("--fps", type=float, default=None)
    phc.add_argument("--max-frames", type=int, default=None)
    phc.add_argument("--force", action="store_true")
    phc.add_argument("--viki-ref", default=None)
    phc.add_argument("--report", default=None)
    phc.add_argument("--backend-check", action="store_true")
    phc.add_argument("--pipeline-check", action="store_true")
    phc.add_argument("--depth-frame", choices=["color", "sensor"], default="color")
    phc.set_defaults(func=_cmd_hocap_import)

    phe = sub.add_parser("hocap-evaluate", help="score an imported HO-Cap episode")
    phe.add_argument("episode")
    phe.add_argument("--out", default=None)
    phe.add_argument("--allow-legacy-landmarks", action="store_true",
                     help="explicitly score an archived landmark-only HO-Cap episode")
    phe.set_defaults(func=_cmd_hocap_evaluate)

    pvf = sub.add_parser(
        "verify-fixture",
        help="verify pinned repository-relative hashes in a fixture manifest (read-only)",
    )
    pvf.add_argument("manifest")
    pvf.add_argument("--root", default=None, help="root directory for relative paths (default: cwd)")
    pvf.set_defaults(func=_cmd_verify_fixture)

    prn = sub.add_parser(
        "run",
        help="extract -> prepare -> [scene perception] -> retarget -> [object-relative]",
    )
    prn.add_argument("episode")
    prn.add_argument("--plan", default=None, help="retarget plan name")
    prn.add_argument("--robot", default=None)
    prn.add_argument("--object-grasp", action=argparse.BooleanOptionalAction, default=None)
    prn.add_argument("--backend", default=None)
    prn.add_argument(
        "--scene-objects",
        type=int,
        default=0,
        help="also build scene/object artifacts for this many non-operator objects",
    )
    prn.add_argument(
        "--scene-object-label",
        choices=["manipulated_object", "other_object", "other_dynamic"],
        default="other_dynamic",
        help="label for automatic prompts; cube-aware retarget requires one manipulated_object",
    )
    prn.add_argument(
        "--scene-prompts",
        default=None,
        help="prompt JSON for the scene branch (implies scene perception)",
    )
    prn.add_argument(
        "--scene-checkpoint",
        default="models/sam2/sam2.1_hiera_small.pt",
    )
    prn.add_argument("--scene-chunk-frames", type=int, default=100)
    prn.add_argument("--force", action="store_true", help="rerun done stages")
    prn.set_defaults(func=_cmd_run)

    si = sub.add_parser("scene-inspect", help="inspect recorded RGB-D and scene preparation capabilities")
    si.add_argument("episode")
    si.set_defaults(func=_cmd_scene_inspect)
    evaluation = sub.add_parser("scene-evaluate",help="evaluate a frozen GS on a disjoint reserved camera recording")
    evaluation.add_argument("episode")
    evaluation.add_argument("--source-run",required=True)
    evaluation.add_argument("--evaluation-episode",required=True)
    evaluation.add_argument("--evaluation-role",choices=["test","development"],default="test")
    evaluation.add_argument("--enqueue",action="store_true")
    evaluation.set_defaults(func=_cmd_scene_evaluate)
    shadow = sub.add_parser("retarget-shadow",help="retarget fitted hand to UR10 and the complete 24-coordinate Shadow hand/wrist")
    shadow.add_argument("episode")
    shadow.add_argument("--seed-plan",default="ur10-shadow-seed")
    shadow.add_argument("--plan",default="ur10-shadow")
    shadow.add_argument("--resume-run",help="warm start from a completed/interrupted/failed calculation checkpoint")
    shadow.add_argument("--coarse-stride",type=int,default=1,help="optional keyframe warm start; final solve/check still uses every original frame")
    shadow.add_argument("--fingers-from-plan",help="preserve an archived Shadow finger trajectory and solve only the arm with full assembly checks")
    shadow.set_defaults(func=_cmd_retarget_shadow)
    pcp = sub.add_parser('camera-plate', help='pinned mask revisions -> photographic plate and measured depth')
    pcp.add_argument('episode')
    pcp.add_argument('--camera', required=True)
    pcp.add_argument('--masks-run', required=True)
    pcp.add_argument('--camera-episode')
    pcp.add_argument('--person-ids', nargs='+', type=int)
    pcp.add_argument('--person-mask-run', action='append', default=[])
    pcp.add_argument('--object-mesh', action='append', default=[], metavar='ID=PATH')
    pcp.add_argument('--object-tracks')
    pcp.add_argument('--object-ids', nargs='+')
    pcp.add_argument('--object-provenance', help='JSON provenance for supplied object tracks')
    pcp.add_argument('--object-hull-dilation', type=int, default=25)
    pcp.add_argument('--person-dilation', type=int, default=13)
    pcp.add_argument('--max-width', type=int, default=0, help='0 uses the mask revision width')
    pcp.add_argument('--depth-frames', nargs='+', type=int)
    pcp.set_defaults(func=_cmd_camera_plate)
    sp = sub.add_parser("scene-prepare", help="prepare metric RGB-D observations and geometry for reconstruction")
    sp.add_argument("episode")
    sp.add_argument("--max-frames", type=int, default=24, help="sampled frames per camera; 0 uses the full recording")
    sp.add_argument("--max-width", type=int, default=640)
    sp.add_argument("--point-stride", type=int, default=4)
    sp.add_argument("--voxel-m", type=float, default=0.01)
    sp.add_argument("--max-points", type=int, default=150000)
    sp.add_argument("--seed-every",type=int,default=1)
    sp.add_argument("--cameras", nargs="+")
    sp.add_argument("--enqueue", action="store_true", help="submit to durable scene-worker queue")
    sp.add_argument("--force", action="store_true", help="create a new preparation run even if a matching run exists")
    sp.set_defaults(func=_cmd_scene_prepare)
    sw = sub.add_parser("scene-worker", help="compatibility alias for `offline-worker --lane gpu`")
    sw.add_argument("--once", action="store_true")
    sw.add_argument("--queue")
    sw.set_defaults(func=_cmd_scene_worker, lane="gpu")
    ow = sub.add_parser(
        "offline-worker",
        help="consume canonical offline jobs for one lane from the shared disk queue",
    )
    ow.add_argument("--lane", choices=["cpu", "gpu"], default="gpu",
                    help="gpu is the default; cpu runs the runtime image")
    ow.add_argument("--once", action="store_true", help="run at most one admitted job")
    ow.add_argument("--queue", help="queue directory (default: config SCENE_JOBS_DIR)")
    ow.set_defaults(func=_cmd_offline_worker)
    poff = sub.add_parser(
        "offline",
        help="normalize and run (or enqueue) one shared offline operation",
        epilog=_offline_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    poff.add_argument("operation", help="implemented operation kind (see registry below)")
    poff.add_argument("episode")
    poff.add_argument("--config-json", required=True, help="operation config JSON object")
    poff.add_argument("--plan", default=None, help="named plan or exact retarget run")
    poff.add_argument("--enqueue", action="store_true", help="submit to the shared disk queue")
    poff.add_argument("--queue", help="queue directory (default: config SCENE_JOBS_DIR)")
    poff.set_defaults(func=_cmd_offline)
    oj = sub.add_parser("offline-jobs", help="list, inspect, cancel or retry queued jobs")
    ojsub = oj.add_subparsers(dest="action", required=True)
    ojl = ojsub.add_parser("list", help="newest first")
    ojl.add_argument("--episode", default=None)
    ojl.add_argument("--lane", choices=["cpu", "gpu"], default=None)
    ojl.add_argument("--state", default=None)
    ojl.add_argument("--queue")
    ojl.set_defaults(func=_cmd_offline_jobs)
    for name, help_text in (("get", "print one job"), ("cancel", "cancel or request cancel"),
                            ("retry", "requeue a terminal job as a new attempt")):
        leaf = ojsub.add_parser(name, help=help_text)
        leaf.add_argument("job_id")
        leaf.add_argument("--queue")
        leaf.set_defaults(func=_cmd_offline_jobs)
    sr = sub.add_parser("scene-runs", help="list reconstruction inputs and saved scene drafts")
    sr.add_argument("episode")
    sr.set_defaults(func=_cmd_scene_runs)
    recipe = sub.add_parser("scene-recipe", help="save a versioned camera/appearance draft")
    recipe.add_argument("episode")
    recipe.add_argument("--reconstruction", required=True, help="completed reconstruction run ID")
    recipe.add_argument("--cameras-json", help="JSON list of OpenCV virtual cameras; defaults to captured cameras")
    recipe.add_argument("--exposure-ev", type=float, default=0)
    recipe.add_argument("--plan", help="pin a named plan or exact retarget run to a trained scene")
    recipe.add_argument("--object-run",help="pin a reconstructed object asset; background must exclude this asset")
    recipe.set_defaults(func=_cmd_scene_recipe)
    clean = sub.add_parser("scene-clean",help="neural foreground masks and observed temporal background completion")
    clean.add_argument("episode")
    clean.add_argument("--source-run",required=True)
    clean.add_argument("--object-run",help="remove this object's projected support from the background")
    clean.add_argument("--person-threshold",type=float,default=.35)
    clean.add_argument("--motion-depth-m",type=float,default=.03)
    clean.add_argument("--dilate-px",type=int,default=3)
    clean.add_argument("--generated-rgb-weight",type=float,default=.05)
    clean.add_argument("--inpaint-backend",choices=["lama","telea","migan","flux_klein"],default="lama")
    clean.add_argument("--keep-static-objects",action="store_true",help="exclude people and depth motion, preserve stationary props")
    clean.add_argument("--person-backend",choices=["deeplab","sam2"],default="deeplab")
    clean.add_argument("--seed-max-points",type=int,default=150000)
    clean.add_argument("--seed-every",type=int,default=1,help="seed geometry cadence; all frames remain training observations")
    clean.add_argument("--enqueue",action="store_true")
    clean.set_defaults(func=_cmd_scene_clean)
    objects = sub.add_parser("scene-objects",help="reconstruct a coloured measured object surface and retain its pose track")
    objects.add_argument("episode")
    objects.add_argument("--source-run",required=True,help="cleaned or trained scene run")
    objects.add_argument("--object-id",type=int)
    objects.add_argument("--support-distance-m",type=float,default=.008)
    objects.add_argument("--voxel-m",type=float,default=.0015)
    objects.add_argument("--min-confidence",type=float,default=.5)
    objects.add_argument("--min-frame-support",type=int,default=2)
    objects.add_argument("--max-edge-m",type=float,default=.012)
    objects.add_argument("--max-points",type=int,default=100000)
    objects.add_argument("--enqueue",action="store_true")
    objects.set_defaults(func=_cmd_scene_objects)
    train = sub.add_parser("scene-train",help="train a depth-supervised Gaussian scene from cleaned RGB-D")
    train.add_argument("episode")
    train.add_argument("--source-run",required=True)
    train.add_argument("--iterations",type=int,default=1500)
    train.add_argument("--max-gaussians",type=int,default=150000)
    train.add_argument("--depth-weight",type=float,default=.3)
    train.add_argument("--normal-weight",type=float,default=.02)
    train.add_argument("--sh-degree",type=int,default=1)
    train.add_argument("--seed",type=int,default=17)
    train.add_argument("--checkpoint-every",type=int,default=100)
    train.add_argument("--geometry-anchor-weight",type=float,default=0)
    train.add_argument("--anchor-sigma-m",type=float,default=.01)
    train.add_argument("--adaptive",action="store_true",help="clone/split/prune within measured GPU memory budget")
    train.add_argument("--gpu-memory-fraction",type=float,default=.85)
    train.add_argument("--backend",choices=["3dgs","2dgs"],default="3dgs")
    train.add_argument("--distortion-weight",type=float,default=.01)
    train.add_argument("--surface-normal-weight",type=float,default=.05)
    train.add_argument("--resume-run")
    train.add_argument("--enqueue",action="store_true")
    train.set_defaults(func=_cmd_scene_train)

    background = sub.add_parser('scene-background', help='restore one photographic background for a calibrated fixed camera')
    background.add_argument('episode')
    background.add_argument('--layers', type=Path, required=True, help='directory with layers.json, plate.png and holes.png')
    background.add_argument('--backend', choices=['lama', 'migan', 'flux_klein'], required=True)
    background.add_argument('--initial-background-run', help='start a refinement from this completed background')
    background.add_argument('--edit-mask', type=Path, help='optional refinement mask inside original holes')
    background.set_defaults(func=_cmd_scene_background)

    robot_render = sub.add_parser('scene-render-robot', help='render calibrated layers from an archived robot plan')
    robot_render.add_argument('episode')
    robot_render.add_argument('--layers', type=Path, required=True)
    robot_render.add_argument('--plan', required=True, help='named plan or exact retarget run')
    robot_render.add_argument('--frames', type=int, nargs='+', help='preview indices; defaults to full episode')
    robot_render.add_argument('--table-bounds-json', help='optional [[xmin,ymin],[xmax,ymax]] on world z=0 for proxy shadows')
    robot_render.set_defaults(func=_cmd_scene_render_robot)

    object_render=sub.add_parser('scene-render-objects',help='render supplied textured object meshes and explicit SE(3) tracks')
    object_render.add_argument('episode')
    object_render.add_argument('--layers',type=Path,required=True)
    object_render.add_argument('--assets-json',type=Path,required=True)
    object_render.add_argument('--frames',type=int,nargs='+')
    object_render.set_defaults(func=_cmd_scene_render_objects)

    compose = sub.add_parser('scene-compose', help='encode aligned local-restoration and object-substitution comparisons')
    compose.add_argument('episode')
    compose.add_argument('--layers', type=Path, required=True)
    compose.add_argument('--robot-run', required=True)
    compose.add_argument('--backgrounds-json', required=True, help='mapping of one or more background names to scene_background run IDs; one selected background is enough for a single view')
    compose.add_argument('--object-run', required=True, help='completed textured object mesh render')
    compose.set_defaults(func=_cmd_scene_compose)

    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
