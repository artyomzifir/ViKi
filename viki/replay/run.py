"""
viki.replay.run
---------------
Optional offline plan check: plan.h5 -> replay.h5.

The dry-run copies planned values, checks numeric validity and available joint
limits, and preserves the legacy archive schema for existing v9 consumers.  A
schema-10 (articulated) plan gets the additive schema-2 archive, which keeps the
complete arm + hand command matrix, its names, and the exact clocks.  Nothing
is executed, solved or re-timed here.
"""

from __future__ import annotations

import json
import logging

import numpy as np

from viki.contracts import (
    Episode,
    REPLAY_KEYS,
    REPLAY_SCHEMA_VERSION,
    REPLAY_V10_KEYS,
    validate_command_timeline,
)
from viki.episode import mark_stage
from viki.replay.driver import load_driver
from viki.replay.screen import screen, screen_articulated
from viki.retarget import load_archive, write_hdf5_archive, plan_episode
from viki.runs import tracked

logger = logging.getLogger(__name__)

_DT_SEMANTICS = (
    "advisory nominal rate only; timestamps (int64 microseconds) are the "
    "authoritative action clock and every interval is non-uniform-safe"
)
_DEFAULT_CONFIG_ORIGINS = ("computed_control", "imported_control")


def _names(raw: object, label: str, columns: int) -> tuple[str, ...]:
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError(f"{label} is missing from the plan")
        try:
            value = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    else:
        value = raw
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty JSON list")
    names = tuple(str(item).strip() for item in value)
    if any(not name for name in names):
        raise ValueError(f"{label} contains an empty name")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} contains duplicate names")
    if len(names) != columns:
        raise ValueError(f"{label} declares {len(names)} names for {columns} columns")
    return names


def _kinematic_report(metrics_json: object) -> tuple[str, str]:
    """Copy the accepted validation report already archived in the plan.

    Returns ``(json_text, source)``.  No FK, IK or physics is run: the report is
    provenance carried forward, or an explicit statement that none exists.
    """
    if not isinstance(metrics_json, str) or not metrics_json.strip():
        return (
            json.dumps({"status": "unavailable", "reason": "plan archives no metrics_json"}),
            "plan.metrics_json: absent",
        )
    metrics = json.loads(metrics_json)
    for origin in _DEFAULT_CONFIG_ORIGINS:
        section = metrics.get(origin)
        if not isinstance(section, dict):
            continue
        report = section.get("validation_report")
        if not isinstance(report, dict):
            return (
                json.dumps(
                    {
                        "status": "unavailable",
                        "origin": origin,
                        "reason": "plan provenance carries no validation_report",
                    },
                    sort_keys=True,
                ),
                f"plan.metrics_json.{origin}",
            )
        if report.get("accepted_kinematic_control") is not True:
            return (
                json.dumps(
                    {
                        "status": "not_accepted",
                        "origin": origin,
                        "reason": "plan provenance report did not accept the control",
                    },
                    sort_keys=True,
                ),
                f"plan.metrics_json.{origin}.validation_report",
            )
        return (
            json.dumps(
                {
                    "status": "accepted_carried",
                    "origin": origin,
                    "claim": "kinematic checks already performed before the plan was "
                    "archived; replay performs no FK, IK, collision or physics check "
                    "and repeats none of those claims",
                    "profile": section.get("validation_profile"),
                    "control_fingerprint": section.get("control_fingerprint"),
                    "report": report,
                },
                sort_keys=True,
            ),
            f"plan.metrics_json.{origin}.validation_report",
        )
    return (
        json.dumps(
            {"status": "unavailable", "reason": "plan has no control provenance section"},
            sort_keys=True,
        ),
        "plan.metrics_json: no control provenance",
    )


def _legacy_archive(ep: Episode, plan, *, driver: str) -> tuple[dict, object, float]:
    """v9 path, byte-for-byte the previous behaviour."""
    q_plan = np.asarray(plan["q"], dtype=np.float64)
    q_approach = np.asarray(
        plan["q_approach"] if "q_approach" in plan else np.empty((0, q_plan.shape[1])),
        dtype=np.float64,
    )
    dt = float(plan["dt"])
    robot = str(plan["robot"])
    command = np.asarray(plan["gripper_command"], dtype=np.float64)
    gripper_model = str(plan["gripper_model"])
    command_names = (
        json.loads(str(plan["gripper_command_names_json"]))
        if "gripper_command_names_json" in plan else []
    )
    if command.shape != (len(q_plan), 1):
        raise ValueError(
            f"the current replay driver accepts one-dimensional gripper "
            f"commands, got {gripper_model!r} {command.shape}"
        )
    # V3 and older plans encoded ``closed`` (1 closed). V4 encodes normalised
    # ``opening`` (0 closed, 1 open). Drivers only see the current convention.
    legacy_closed = command_names == ["closed"] or (
        not command_names and gripper_model == "binary"
    )
    gripper = 1.0 - command[:, 0] if legacy_closed else command[:, 0]
    if not np.isfinite(gripper).all() or np.any(gripper < 0.0) or np.any(gripper > 1.0):
        raise ValueError("gripper command must be a normalised opening in [0, 1]")
    if q_approach.ndim != 2 or q_approach.shape[1:] != q_plan.shape[1:]:
        raise ValueError("q_approach must have the same joint dimension as q")
    approach_gripper = np.full(
        len(q_approach), gripper[0] if len(gripper) else 1.0, dtype=np.float64,
    )
    q_execute = np.concatenate((q_approach, q_plan), axis=0)
    gripper_execute = np.concatenate((approach_gripper, gripper), axis=0)

    drv = load_driver(driver)
    try:
        log = drv.execute(q_execute, gripper_execute, dt)
    finally:
        drv.close()
    if len(log.q_attained) != len(q_execute):
        raise RuntimeError("replay driver returned a trajectory with the wrong length")
    approach_frames = len(q_approach)
    q_attained = np.asarray(log.q_attained)[approach_frames:]
    gripper_attained = np.asarray(log.gripper_attained)[approach_frames:]
    controller_residual = np.asarray(log.controller_residual)[approach_frames:]

    # Check the complete plan, including the transition from home.
    verdict = screen(np.asarray(log.q_attained), robot)
    archive = {
        # Keep replay.h5 aligned one-to-one with the demonstrated frames used by
        # export. The approach was checked above, but has no human
        # observation/annotation counterpart.
        "q_attained": q_attained,
        "gripper_attained": gripper_attained,
        "controller_residual": controller_residual,
        "verdict": verdict.verdict,
        "rejection_cause": verdict.cause,
        "resolve_attempts": 0,
        "robot": robot,
        "dt": dt,
    }
    assert set(archive) == set(REPLAY_KEYS)
    return archive, verdict, dt


def _articulated_archive(ep: Episode, plan, *, driver: str) -> tuple[dict, object, float]:
    """schema-10 path: preserve the full 6-arm + 24-hand command matrix."""
    q_plan = np.asarray(plan["q"])
    if q_plan.ndim != 2 or not q_plan.size or not np.isfinite(q_plan).all():
        raise ValueError("plan q must be a finite, non-empty (T, nq) array")
    hand = np.asarray(plan["gripper_command"])
    frames, arm_columns = q_plan.shape
    if hand.ndim != 2 or hand.shape[0] != frames or hand.shape[1] < 2:
        raise ValueError(
            "a schema-10 articulated plan needs a finite (T, D>1) "
            f"gripper_command matrix, got {hand.shape}"
        )
    if not np.isfinite(hand).all():
        raise ValueError("gripper_command must be finite")
    dt = float(plan["dt"])
    robot = str(plan["robot"])
    urdf_path = str(plan["gripper_description"]) if "gripper_description" in plan else ""
    joint_names = _names(
        plan["joint_names_json"] if "joint_names_json" in plan else "", "joint_names_json",
        arm_columns,
    )
    hand_names = _names(
        plan["gripper_command_names_json"]
        if "gripper_command_names_json" in plan else "",
        "gripper_command_names_json", hand.shape[1],
    )
    names = joint_names + hand_names
    if len(set(names)) != len(names):
        raise ValueError("arm and hand command names overlap")
    command_matrix = np.concatenate((q_plan, hand), axis=1)
    if command_matrix.dtype != q_plan.dtype and q_plan.dtype != hand.dtype:
        raise ValueError(
            "arm and hand command arrays must share a dtype so the archived "
            f"matrix is exact, got {q_plan.dtype} and {hand.dtype}"
        )

    times = np.asarray(plan["timestamps"])
    source_times = np.asarray(plan["source_timestamps_us"])
    frame_indices = np.asarray(plan["source_frame_indices"])
    source_times, times_c, frame_indices = validate_command_timeline(
        source_times, times, frame_indices
    )

    q_approach = np.asarray(
        plan["q_approach"] if "q_approach" in plan else np.empty((0, arm_columns)),
        dtype=q_plan.dtype,
    )
    if q_approach.ndim != 2 or q_approach.shape[1] != arm_columns:
        raise ValueError("q_approach must have the same joint dimension as q")
    approach_frames = len(q_approach)
    # The plan has no approach clock and no approach hand command: hold the
    # first articulated row for the whole approach, exactly as the scalar path
    # holds the first opening.
    hand_approach = np.repeat(hand[:1], approach_frames, axis=0) if approach_frames else hand[:0]
    q_execute = np.concatenate((q_approach, q_plan), axis=0)
    matrix_execute = (
        np.concatenate(
            (np.concatenate((q_approach, hand_approach), axis=1), command_matrix), axis=0
        )
        if approach_frames
        else command_matrix
    )

    drv = load_driver(driver)
    try:
        log = drv.execute(q_execute, matrix_execute, dt)
    finally:
        drv.close()
    if len(log.q_attained) != len(q_execute):
        raise RuntimeError("replay driver returned a trajectory with the wrong length")
    attained = np.asarray(log.gripper_attained)
    if attained.shape != matrix_execute.shape or attained.dtype != matrix_execute.dtype:
        raise RuntimeError("replay driver changed the articulated command matrix")
    attained_demo = attained[approach_frames:]

    verdict = screen_articulated(
        attained,
        names,
        timestamps_us=times_c,
        urdf_path=urdf_path,
        approach_frames=approach_frames,
    )
    report_json, report_source = _kinematic_report(
        plan["metrics_json"] if "metrics_json" in plan else ""
    )
    archive = {
        "archive_schema_version": REPLAY_SCHEMA_VERSION,
        "command_matrix": attained_demo,
        "command_names_json": json.dumps(list(names)),
        "arm_command": q_plan.copy(),
        "hand_command": hand.copy(),
        "joint_names_json": json.dumps(list(joint_names)),
        "hand_command_names_json": json.dumps(list(hand_names)),
        "command_dtype": str(np.asarray(attained_demo).dtype),
        "timestamps": times_c,
        "source_timestamps_us": source_times,
        "source_frame_indices": frame_indices,
        "dt": dt,
        "dt_semantics": _DT_SEMANTICS,
        "controller_residual": np.asarray(log.controller_residual)[approach_frames:],
        "resolve_attempts": 0,
        "verdict": verdict.verdict,
        "rejection_cause": verdict.cause,
        "robot": robot,
        "robot_key": str(plan["robot_key"]) if "robot_key" in plan else "",
        "gripper_model": str(plan["gripper_model"]) if "gripper_model" in plan else "",
        "urdf_path": urdf_path,
        "copies_of_plan": True,
        "physical_unverified": True,
        "kinematic_report_json": report_json,
        "kinematic_report_source": report_source,
        "joint_limit_check": verdict.joint_limit_check,
        "joint_limit_source": verdict.joint_limit_source,
        "speed_limit_check": verdict.speed_limit_check,
        "speed_limit_source": verdict.speed_limit_source,
    }
    bad = [key for key in REPLAY_V10_KEYS if key not in archive]
    if bad or set(archive) != set(REPLAY_V10_KEYS):
        raise RuntimeError(
            f"replay archive does not match REPLAY_V10_KEYS: missing={bad}, "
            f"unexpected={sorted(set(archive) - set(REPLAY_V10_KEYS))}"
        )
    if verdict.notes:
        logger.info("replay %s limits: %s", ep.id, verdict.notes)
    return archive, verdict, dt


@tracked("replay", lambda a: {
    "config": {"driver": a["driver"]}, "inputs": [a["ep"].plan_h5],
    "outputs": [a["ep"].replay_h5], "dependencies": ["retarget"]})
def _replay_episode(
    ep: Episode,
    *,
    driver: str = "dryrun",
) -> str:
    """Check a plan offline and write ``replay.h5`` (v9 or v10 archive)."""
    if not ep.plan_h5.exists():
        raise FileNotFoundError(f"no plan.h5 for episode {ep.id}; run retarget first")

    with load_archive(ep.plan_h5) as plan:
        schema = int(plan["schema_version"]) if "schema_version" in plan else 9
        if schema >= 10:
            archive, verdict, dt = _articulated_archive(ep, plan, driver=driver)
            write_hdf5_archive(ep.replay_h5, archive, schema="viki_replay_hdf5_v2")
        else:
            archive, verdict, dt = _legacy_archive(ep, plan, driver=driver)
            write_hdf5_archive(ep.replay_h5, archive)

    mark_stage(
        ep, "replay",
        verdict=verdict.verdict,
        rejection_cause=verdict.cause,
        driver=driver,
        archive_schema=REPLAY_SCHEMA_VERSION if schema >= 10 else 1,
        joint_limit_check=verdict.joint_limit_check,
        speed_limit_check=verdict.speed_limit_check,
    )
    logger.info("replay %s: verdict=%s cause=%s", ep.id, verdict.verdict, verdict.cause or "-")
    return str(ep.replay_h5)


def replay_episode(ep: Episode, *, driver: str = "dryrun", plan_id: str | None = None) -> str:
    return _replay_episode(plan_episode(ep, plan_id, require_current=True), driver=driver)
