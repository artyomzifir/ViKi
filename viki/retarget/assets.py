"""Pinned standalone tool assets not supplied by robot_descriptions."""

from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
import zipfile

from viki import config
from viki.runs import current_run, file_hash

ROBOTIQ140_COMMIT = "49167c4f44a1da2b564715fba3e729c8ce958b63"
ROBOTIQ140_ARCHIVE_SHA256 = "4d025ff11f9ff04d24b2bb2e518574106139d0d1b5c649e90fe14b9537d1b244"
ROBOTIQ140_URL = f"https://codeload.github.com/robotiq/robotiq-ros/zip/{ROBOTIQ140_COMMIT}"


def robotiq140_description() -> tuple[str, list[str]]:
    """Resolve the vendor's BSD-3 model without ROS or robot drivers.

    Preserve notices and verify the pinned source archive and extracted files.
    Xacro retains the vendor pad contact frames, mimic joints and mesh geometry.
    """
    root = Path(getattr(config, "MODELS_DIR", "models")) / "robot_descriptions" / "robotiq_2f140" / ROBOTIQ140_COMMIT
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".asset.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        archive = root / "source.zip"
        if not archive.is_file():
            import requests
            response = requests.get(ROBOTIQ140_URL, timeout=60)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != ROBOTIQ140_ARCHIVE_SHA256:
                raise ValueError("Robotiq 2F-140 source archive checksum mismatch")
            fd, temporary = tempfile.mkstemp(dir=root)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(response.content)
                os.replace(temporary, archive)
            finally:
                Path(temporary).unlink(missing_ok=True)
        if file_hash(archive) != ROBOTIQ140_ARCHIVE_SHA256:
            raise ValueError("Robotiq 2F-140 cached source archive changed")
        prefix = f"robotiq-ros-{ROBOTIQ140_COMMIT}/"
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                if not member.filename.startswith(prefix) or member.is_dir():
                    continue
                relative = Path(member.filename[len(prefix):])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("invalid Robotiq source archive path")
                if not (str(relative).startswith("grippers/robotiq_description/")
                        or str(relative) in {"LICENSE", "grippers/LICENSE"}):
                    continue
                data = source.read(member)
                destination = root / relative
                if destination.exists():
                    if file_hash(destination) != hashlib.sha256(data).hexdigest():
                        raise ValueError(f"Robotiq 2F-140 pinned asset changed: {relative}")
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(data)
        package = (root / "grippers" / "robotiq_description").resolve()
        from xacrodoc import XacroDoc
        from xacrodoc.packages import update_package_cache
        update_package_cache({"robotiq_description": str(package)})
        text = f'''<robot name="robotiq_2f140" xmlns:xacro="http://www.ros.org/wiki/xacro">
          <xacro:include filename="{package}/urdf/robotiq_2f_140_macro.urdf.xacro"/>
          <link name="viki_tool_mount"/>
          <xacro:robotiq_gripper name="robotiq_2f140" prefix="" parent="viki_tool_mount"
                                include_ros2_control="false">
            <origin xyz="0 0 0" rpy="0 0 0"/>
          </xacro:robotiq_gripper>
        </robot>'''
        document = XacroDoc.from_string(text)
        urdf_text = document.to_urdf_string(use_protocols=False)
        urdf = root / "robotiq_2f140.urdf"
        if not urdf.exists() or urdf.read_text() != urdf_text:
            fd, temporary = tempfile.mkstemp(dir=root, suffix=".urdf")
            try:
                with os.fdopen(fd, "w") as stream:
                    stream.write(urdf_text)
                os.replace(temporary, urdf)
            finally:
                Path(temporary).unlink(missing_ok=True)
        run = current_run()
        if run is not None:
            run.add_inputs([archive, root / "grippers" / "LICENSE", urdf])
            run.value.setdefault("asset_sources", {})["robotiq_2f140"] = {
                "url": ROBOTIQ140_URL, "commit": ROBOTIQ140_COMMIT,
                "archive_sha256": ROBOTIQ140_ARCHIVE_SHA256, "license": "BSD-3-Clause"}
            run.save()
        return str(urdf), [str(package.parent)]
