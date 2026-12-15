"""
viki.replay.driver
------------------
Offline dry-run of a synthesised joint trajectory.

The only driver echoes planned values with a NaN residual. Legacy archive
field names are retained for compatibility with existing episode files.

Two gripper forms are accepted:

* a scalar ``(T,)`` normalised opening in ``[0, 1]`` — the historical v9 form,
  echoed as ``float64`` exactly as before;
* a finite ``(T, D>1)`` command matrix — articulated hand channels in radians.
  Values are echoed unchanged (dtype included); the ``[0, 1]`` gate only
  describes a scalar opening and is never applied to articulated commands.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class ProprioLog:
    """Dry-run values; ``*_attained`` are legacy names for copies of the plan.

    ``gripper_attained`` is ``(T,)`` for a scalar opening and ``(T, D)`` for an
    articulated command matrix.
    """

    q_attained: np.ndarray  # (T, nq)
    gripper_attained: np.ndarray  # (T,) float or (T, D) float
    controller_residual: np.ndarray  # (T,) float, NaN if not measured


class RobotDriver(ABC):
    name: str

    @abstractmethod
    def execute(
        self, q_traj: np.ndarray, gripper: np.ndarray, dt: float
    ) -> ProprioLog: ...

    def close(self) -> None:
        """Release local resources. Default: nothing to do."""


class DryRunDriver(RobotDriver):
    """Echoes the plan; residual is NaN."""

    name = "dryrun"

    def execute(self, q_traj: np.ndarray, gripper: np.ndarray, dt: float) -> ProprioLog:
        q = np.asarray(q_traj, dtype=np.float64)
        g = np.asarray(gripper)
        if g.ndim == 1:
            # Legacy scalar form: validated as a normalised opening and echoed
            # as float64, exactly as earlier releases did.
            g = np.asarray(gripper, dtype=np.float64)
            if g.shape != (len(q),) or not np.isfinite(g).all():
                raise ValueError("gripper opening must be a finite (T,) trajectory")
            if np.any(g < 0.0) or np.any(g > 1.0):
                raise ValueError("gripper opening must stay in [0, 1]")
        elif g.ndim == 2:
            # Articulated form: D>1 named hand channels in radians.  These are
            # joint coordinates, not an opening, so only finiteness is checked.
            if g.shape[0] != len(q) or g.shape[1] < 2 or not np.isfinite(g).all():
                raise ValueError(
                    "articulated gripper commands must be a finite (T, D>1) "
                    "matrix of joint coordinates in radians"
                )
            q = np.asarray(q_traj)
            if not np.isfinite(q).all():
                raise ValueError("commanded joint trajectory must be finite")
            g = g.copy()
        else:
            raise ValueError(
                "gripper must be a (T,) opening or a finite (T, D>1) matrix, "
                f"got shape {g.shape}"
            )
        return ProprioLog(
            q_attained=q.copy(),
            gripper_attained=g.copy(),
            controller_residual=np.full(len(q), np.nan),
        )


_DRIVERS: dict[str, type[RobotDriver]] = {"dryrun": DryRunDriver}


def load_driver(name: str = "dryrun", **kwargs) -> RobotDriver:
    try:
        cls = _DRIVERS[name]
    except KeyError:
        raise ValueError(
            f"unknown driver {name!r}; known: {', '.join(sorted(_DRIVERS))}"
        ) from None
    return cls(**kwargs)
