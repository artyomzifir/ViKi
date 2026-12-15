"""The neutral job store and the legacy scene-job name are one class."""


def test_scene_job_store_is_compatibility_alias():
    from viki.jobs import OfflineJobStore
    from viki.synthesis import SceneJobStore

    assert SceneJobStore is OfflineJobStore


def test_jobs_module_has_no_server_import():
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[2] / "viki" / "jobs.py"
    tree = ast.parse(source.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("viki.server"), node.module
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("viki.server"), alias.name
