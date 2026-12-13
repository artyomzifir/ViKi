import numpy as np

from experiments import shadow_hand_fit
from viki.retarget.hand_profiles import HUMAN_FROM_SHADOW, SHADOW_SEGMENT_DIRECTIONS_V1


def test_compatibility_adapter_delegates_to_public_stages(monkeypatch):
    calls = {}

    def fake_geometry(clean):
        calls["clean"] = clean
        return "track"

    def fake_fit(track, model, *, profile, report=None):
        calls.update(track=track, model=model, profile=profile, report=report)
        return {"rh_WRJ1": np.zeros(1)}

    monkeypatch.setattr(shadow_hand_fit, "hand_geometry_from_clean", fake_geometry)
    monkeypatch.setattr(shadow_hand_fit, "fit_hand_geometry", fake_fit)
    collision = object()  # historical argument, never used by the objective
    clean = {"archive": True}
    model = object()

    result = shadow_hand_fit.fit_shadow(clean, model, collision)

    assert calls == {
        "clean": clean, "track": "track", "model": model,
        "profile": SHADOW_SEGMENT_DIRECTIONS_V1, "report": None,
    }
    assert result == {"rh_WRJ1": np.zeros(1)}
    np.testing.assert_array_equal(shadow_hand_fit.HUMAN_FROM_SHADOW, HUMAN_FROM_SHADOW)
