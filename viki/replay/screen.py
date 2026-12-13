"""
viki.replay.screen
------------------
Numeric and joint-limit checks for an offline plan copy.

An accepted input receives ``dry-run``. Collision and task-level evaluation
belong to the retarget solver and separate simulator experiments.

The legacy :func:`screen` keeps its v9 contract.  :func:`screen_articulated`
checks a schema-10 command matrix against the named limits of the *archived*
vendor URDF assembly, using the plan's real action timestamps.  It never calls
``robot_descriptions`` (no download, no default gripper), and limits it cannot
read are reported as ``unknown``/``partial`` instead of passing silently.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from viki.contracts import strict_int64_vector

logger = logging.getLogger(__name__)

_POSITION_TOLERANCE_RAD = 1e-6
_SPEED_TOLERANCE_RAD_S = 1e-6


@dataclass
class Verdict:
    verdict: str  # reject | dry-run
    cause: str  # "" | joint_limit | joint_speed
    joint_limit_check: str = "unknown"  # checked | partial | unknown
    joint_limit_source: str = ""
    speed_limit_check: str = "unknown"  # checked | partial | unknown
    speed_limit_source: str = ""
    notes: str = ""


@dataclass(frozen=True)
class ArticulatedLimits:
    """Named limits read from the archived assembly, NaN where unavailable."""

    position: np.ndarray | None  # (D, 2); NaN row = no bound declared
    speed: np.ndarray | None  # (D,); NaN = no velocity limit declared
    source: str
    unknown: tuple[str, ...]  # joint names with at least one missing limit
    continuous: tuple[str, ...] = ()  # joints declared continuous in the URDF


def _status(mask: np.ndarray) -> str:
    known = int(np.count_nonzero(mask))
    if known == 0:
        return "unknown"
    return "checked" if known == mask.size else "partial"


def archived_urdf_limits(urdf_path: object, names: tuple[str, ...]) -> ArticulatedLimits:
    """Read position and velocity limits for exactly ``names`` from a URDF.

    Nothing is downloaded and no gripper default is invented: the only source
    is the vendor assembly recorded in the plan.  Missing files, unparsable
    XML and joints without a declared limit stay NaN and therefore count as
    unchecked, never as a pass.
    """
    names = tuple(str(name) for name in names)
    raw = "" if urdf_path is None else str(urdf_path).strip()
    path = Path(raw).expanduser() if raw else None
    if path is None or not path.is_file():
        reason = (
            "no URDF path is archived in the plan"
            if path is None
            else f"archived URDF is not readable: {path}"
        )
        return ArticulatedLimits(None, None, reason, names)
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        return ArticulatedLimits(None, None, f"archived URDF is unparsable: {exc}", names)

    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    position = np.full((len(names), 2), np.nan, dtype=np.float64)
    speed = np.full(len(names), np.nan, dtype=np.float64)
    unknown: list[str] = []
    continuous: list[str] = []
    for index, name in enumerate(names):
        joint = joints.get(name)
        if joint is None:
            unknown.append(name)
            continue
        kind = str(joint.get("type", "")).strip().lower()
        limit = joint.find("limit")
        if kind == "continuous":
            # URDF: a continuous joint has no position bound by definition.
            position[index] = (-np.inf, np.inf)
            continuous.append(name)
        elif limit is not None and limit.get("lower") is not None and limit.get("upper") is not None:
            position[index] = (float(limit.get("lower")), float(limit.get("upper")))
        else:
            unknown.append(name)
        if limit is not None and limit.get("velocity") is not None:
            value = float(limit.get("velocity"))
            if np.isfinite(value) and value > 0.0:
                speed[index] = value
        if name not in unknown and not np.isfinite(speed[index]):
            unknown.append(name)
    return ArticulatedLimits(
        position=position,
        speed=speed,
        source=f"archived_urdf:{path}",
        unknown=tuple(unknown),
        continuous=tuple(continuous),
    )


def _joint_limits(robot_description: str):
    """Physical arm-angle limits in plan joint order, or unavailable."""
    try:
        from viki.retarget.robots import normalize_robot

        robot = normalize_robot(robot_description)
        if robot.position_limits is not None:
            limits = np.asarray(robot.position_limits, dtype=np.float64)
            return limits[:, 0], limits[:, 1]
        from viki.retarget.run import _load_robot_description

        model = _load_robot_description(robot.description).model
        lower = []
        upper = []
        for name in robot.joint_names:
            joint_id = int(model.getJointId(name))
            if int(model.nqs[joint_id]) != 1:
                lower.append(-np.inf)
                upper.append(np.inf)
                continue
            q_index = int(model.idx_qs[joint_id])
            lower.append(float(model.lowerPositionLimit[q_index]))
            upper.append(float(model.upperPositionLimit[q_index]))
        return np.asarray(lower), np.asarray(upper)
    except Exception as exc:  # pragma: no cover - depends on optional model cache
        logger.warning("joint-limit screen skipped (%s): %s", robot_description, exc)
        return None, None


def screen(
    q_plan: np.ndarray,
    robot_description: str,
) -> Verdict:
    q = np.asarray(q_plan, dtype=np.float64)
    if q.ndim != 2 or not q.size or not np.isfinite(q).all():
        raise ValueError("plan must be a finite, non-empty (T, nq) trajectory")

    q_min, q_max = _joint_limits(robot_description)
    if q_min is None or q.shape[1] != q_min.shape[0]:
        return Verdict("dry-run", "", joint_limit_source=f"{robot_description}: unavailable")
    if np.any(q < q_min - _POSITION_TOLERANCE_RAD) or np.any(q > q_max + _POSITION_TOLERANCE_RAD):
        return Verdict(
            "reject", "joint_limit",
            joint_limit_check="checked",
            joint_limit_source=f"{robot_description}: robot position limits",
        )
    return Verdict(
        "dry-run", "",
        joint_limit_check="checked",
        joint_limit_source=f"{robot_description}: robot position limits",
    )


def screen_articulated(
    command_matrix: np.ndarray,
    names: tuple[str, ...],
    *,
    timestamps_us: np.ndarray,
    urdf_path: object,
    approach_frames: int = 0,
) -> Verdict:
    """Check every named column against the archived assembly's real limits.

    Position limits cover the whole matrix, approach rows included.  Speed is
    measured from the plan's exact action timestamps over demonstrated frames
    only; the approach has no declared action clock, so its segment is left
    unchecked and reported as such instead of being timed with ``dt``.
    """
    q = np.asarray(command_matrix)
    if q.ndim != 2 or not q.size or not np.isfinite(q).all():
        raise ValueError("command matrix must be a finite, non-empty (T, D) trajectory")
    names = tuple(str(name) for name in names)
    if len(names) != q.shape[1]:
        raise ValueError(
            f"{len(names)} command names cannot describe {q.shape[1]} columns"
        )
    if len(set(names)) != len(names):
        raise ValueError("command names contain duplicates")
    times = strict_int64_vector(timestamps_us, name="action timestamps")
    demo = q[int(approach_frames) :]
    if len(demo) != len(times):
        raise ValueError(
            "action timestamps must align with the demonstrated command rows: "
            f"{len(times)} timestamps, {len(demo)} rows"
        )
    if len(times) > 1 and np.any(times[1:] <= times[:-1]):
        raise ValueError("action timestamps must be strictly increasing integers")

    limits = archived_urdf_limits(urdf_path, names)
    verdict, cause = "dry-run", ""
    notes: list[str] = []

    if limits.position is None:
        joint_check = "unknown"
    else:
        bounded = ~np.isnan(limits.position).any(axis=1)
        joint_check = _status(bounded)
        lower = limits.position[bounded, 0]
        upper = limits.position[bounded, 1]
        if np.any(q[:, bounded] < lower - _POSITION_TOLERANCE_RAD) or np.any(
            q[:, bounded] > upper + _POSITION_TOLERANCE_RAD
        ):
            verdict, cause = "reject", "joint_limit"
    if limits.unknown:
        notes.append("no limit for: " + ", ".join(limits.unknown))

    if limits.speed is None:
        speed_check = "unknown"
    else:
        timed = ~np.isnan(limits.speed)
        speed_check = _status(timed)
        if len(times) > 1:
            # Python-int differences cannot wrap: ``int64.min -> int64.max`` is a
            # real 2**64-1 us interval, while ``np.diff`` would report -1.
            dt_s = np.asarray(
                [int(times[i + 1]) - int(times[i]) for i in range(len(times) - 1)],
                dtype=np.float64,
            ) / 1e6
            rates = np.abs(np.diff(demo, axis=0)) / dt_s[:, None]
            if np.any(rates[:, timed] > limits.speed[None, timed] + _SPEED_TOLERANCE_RAD_S):
                if verdict != "reject":
                    verdict, cause = "reject", "joint_speed"
        elif len(times) == 1:
            speed_check = "unknown"
            notes.append("a single frame has no speed segment")
    if approach_frames:
        notes.append(
            f"{int(approach_frames)} approach rows were position-checked; the "
            "approach segment has no action clock and is not speed-checked"
        )
    if limits.continuous:
        notes.append("continuous (unbounded) joints: " + ", ".join(limits.continuous))

    return Verdict(
        verdict=verdict,
        cause=cause,
        joint_limit_check=joint_check,
        joint_limit_source=limits.source,
        speed_limit_check=speed_check,
        speed_limit_source=limits.source,
        notes="; ".join(notes),
    )
