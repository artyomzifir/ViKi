"""Resolve fixed URDF mount chains without importing a robotics stack.

Frame names alone do not define axes: a fixed mount is the product of the
``origin`` transforms on the unique fixed-joint chain between two links.  Both
the Shadow assembly builder and the imported-control serializer use exactly
this resolver, so a mount archived in a plan and a mount embedded in an
assembled URDF cannot disagree by construction.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def fixed_link_transform(tree, parent: str, child: str) -> np.ndarray:
    """Return ``T_parent_child`` for a chain of fixed URDF joints.

    ``tree`` is a parsed ``<robot>`` element (or any element containing the
    joints).  Every link traversed from ``child`` up to ``parent`` must be
    reached through a ``fixed`` joint; crossing a moving joint or a missing
    link raises ``ValueError`` instead of guessing an identity mount.
    """
    if child == parent:
        return np.eye(4)
    joints = {j.find("child").get("link"): j for j in tree.findall("joint")}
    visited = set()
    result = np.eye(4)
    while child != parent:
        if child in visited or child not in joints:
            raise ValueError(f"no fixed chain from {parent!r} to {child!r}")
        visited.add(child)
        joint = joints[child]
        if joint.get("type") != "fixed":
            raise ValueError(
                f"mount reference crosses a moving joint {joint.get('name')!r}"
            )
        origin = joint.find("origin")
        transform = np.eye(4)
        if origin is not None:
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
        result = transform @ result
        child = joint.find("parent").get("link")
    return result
