"""Plan identity rules for ``viki.workflows`` requests.

Focused, data-only: no stage runs and no episode files are touched.
"""

from __future__ import annotations

from viki.workflows import SCHEMA, _fingerprint, request_from_json, request_to_json


def _request(*, kind="replay", plan, config=None, inputs=()):
    request = {
        "schema": SCHEMA,
        "kind": kind,
        "episode": "/episodes/e",
        "lane": "cpu",
        "plan": plan,
        "config": config or {},
        "inputs": list(inputs),
        "upstream": [],
        "details": {},
        "dependencies": {"executor": kind, "python": "3", "packages": {}},
    }
    request["fingerprint"] = _fingerprint(request)
    return request


def test_input_plan_alias_is_not_identity():
    first = _request(plan={"requested": "work", "run_id": "run-a"},
                     inputs=[{"path": "/p", "sha256": "a" * 64}])
    second = _request(plan={"requested": "renamed", "run_id": "run-a"},
                      inputs=[{"path": "/p", "sha256": "a" * 64}])
    assert first["fingerprint"] == second["fingerprint"]


def test_input_plan_different_run_changes_fingerprint():
    first = _request(plan={"requested": "work", "run_id": "run-a"})
    second = _request(plan={"requested": "work", "run_id": "run-b"})
    assert first["fingerprint"] != second["fingerprint"]


def test_output_plan_name_is_identity():
    first = _request(kind="articulated_retarget",
                     plan={"requested": "plan-a", "run_id": None})
    second = _request(kind="articulated_retarget",
                      plan={"requested": "plan-b", "run_id": None})
    assert first["fingerprint"] != second["fingerprint"]


def test_output_name_survives_json_roundtrip():
    request = _request(kind="articulated_retarget",
                       plan={"requested": "plan-a", "run_id": None})
    assert request_from_json(request_to_json(request)) == request
