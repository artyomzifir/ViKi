import json

import numpy as np
import pytest

from viki.contracts import HAND_LM_COUNT, Episode, HandGeometryTrack, LM
from viki.perception import hand_geometry_from_clean, load_hand_geometry
from viki.perception import hand_model as hm

NAMES = tuple(lm.name for lm in LM)


def _track(**overrides):
    count = 2
    kwargs = dict(
        timestamps_us=np.array([0, 33333], dtype=np.int64),
        joint_names=NAMES,
        joints_palm_m=np.zeros((count, HAND_LM_COUNT, 3)),
        palm_positions_world=np.zeros((count, 3)),
        palm_rotations_world=np.tile(np.eye(3), (count, 1, 1)),
        valid=np.array([True, False]),
        coordinate_frame="world",
        provenance={"model_source": "test"},
    )
    kwargs.update(overrides)
    return HandGeometryTrack(**kwargs)


def test_dto_accepts_canonical_layout_and_copies_arrays():
    joints = np.zeros((2, HAND_LM_COUNT, 3))
    joints[1] = np.nan  # invalid rows may be padded
    track = _track(joints_palm_m=joints)
    assert track.joint_names == tuple(lm.name for lm in LM)
    assert track.timestamps_us.dtype == np.int64
    assert not track.timestamps_us.flags.writeable
    assert not track.joints_palm_m.flags.writeable


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"joint_names": (NAMES[1], NAMES[0]) + NAMES[2:]}, "LM index order"),
        ({"joints_palm_m": np.zeros((2, 20, 3))}, "joints_palm_m must have shape"),
        ({"palm_positions_world": np.zeros((3, 3))}, "palm_positions_world must have shape"),
        ({"valid": np.array([True])}, "valid must be one-dimensional"),
        ({"valid": np.array([1.0, 0.0])}, "valid must be boolean"),
        ({"coordinate_frame": ""}, "coordinate_frame"),
    ],
)
def test_dto_rejects_layout_drift(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _track(**kwargs)


def test_dto_requires_finite_data_on_valid_rows():
    joints = np.zeros((2, HAND_LM_COUNT, 3))
    joints[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="joints_palm_m must be finite on valid rows"):
        _track(joints_palm_m=joints)
    positions = np.zeros((2, 3))
    positions[0, 1] = np.inf
    with pytest.raises(ValueError, match="palm_positions_world must be finite"):
        _track(palm_positions_world=positions)


def test_geometry_matches_neutralised_fk_and_does_not_write(tmp_path):
    pin = pytest.importorskip("pinocchio")
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    params = hm.HandParams(
        root_xyz={f: np.array([.04, .02 * i, 0.]) for i, f in enumerate(fingers)},
        root_rpy={f: np.zeros(3) for f in fingers},
        bone_len={f: np.array([.035, .025, .02]) for f in fingers},
        radius={f: np.full(3, .008) for f in fingers},
    )
    hand = hm.build(params)
    q = np.tile(pin.neutral(hand.model), (2, 1))
    q[1, 7] = 0.4  # a real finger flexion on the second row
    positions = np.array([[.1, .2, .3], [.4, .5, .6]])
    rotations = np.tile(np.eye(3), (2, 1, 1))
    ep = Episode(tmp_path / "episode")
    ep.root.mkdir()
    np.savez(
        ep.cln_npz,
        timestamps=np.array([0, 33333], dtype=np.int32),
        valid=np.array([True, True]),
        coordinate_frame=np.asarray("viki_world"),
        hand_fit_joint_angles=q,
        hand_fit_positions=positions,
        hand_fit_rotations=rotations,
        hand_fit_model_nq=np.int64(hand.model.nq),
        geometry_hand_params_json=np.asarray(json.dumps(params.as_dict())),
    )
    before = ep.cln_npz.read_bytes()

    with np.load(ep.cln_npz, allow_pickle=False) as archive:
        from_clean = hand_geometry_from_clean(archive)
    track = load_hand_geometry(ep)

    for t in range(2):
        neutral = q[t].copy()
        neutral[:3] = 0
        neutral[3:7] = (0, 0, 0, 1)
        expected = hm.fk_landmark_positions(hand, neutral, list(range(21)))
        np.testing.assert_allclose(track.joints_palm_m[t], expected, atol=1e-9)
        assert np.allclose(from_clean.joints_palm_m[t], expected, atol=1e-9)
    np.testing.assert_allclose(track.joints_palm_m[:, int(LM.WRIST)], 0, atol=1e-12)
    np.testing.assert_array_equal(track.palm_positions_world, positions)
    np.testing.assert_array_equal(track.palm_rotations_world, rotations)
    assert track.timestamps_us.dtype == np.int64
    assert track.coordinate_frame == "viki_world"
    assert ep.cln_npz.read_bytes() == before


def test_loader_rejects_model_nq_mismatch(tmp_path):
    pytest.importorskip("pinocchio")
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    params = hm.HandParams(
        root_xyz={f: np.array([.04, .02 * i, 0.]) for i, f in enumerate(fingers)},
        root_rpy={f: np.zeros(3) for f in fingers},
        bone_len={f: np.array([.035, .025, .02]) for f in fingers},
        radius={f: np.full(3, .008) for f in fingers},
    )
    hand = hm.build(params)
    ep = Episode(tmp_path / "episode")
    ep.root.mkdir()
    np.savez(
        ep.cln_npz,
        timestamps=[0],
        valid=[True],
        coordinate_frame="world",
        hand_fit_joint_angles=np.zeros((1, hand.model.nq)),
        hand_fit_positions=np.zeros((1, 3)),
        hand_fit_rotations=np.eye(3)[None],
        hand_fit_model_nq=np.int64(hand.model.nq + 1),
        geometry_hand_params_json=np.asarray(json.dumps(params.as_dict())),
    )
    with pytest.raises(ValueError, match="stored fitted-hand nq"):
        load_hand_geometry(ep)


def test_dto_accepts_integer_valid_flags_only_zero_or_one():
    track = _track(valid=np.array([1, 0], dtype=np.int8))
    assert track.valid.dtype == bool
    assert track.valid.tolist() == [True, False]
    with pytest.raises(ValueError, match="valid integers must be 0 or 1"):
        _track(valid=np.array([1, 2], dtype=np.int64))


def test_dto_requires_strictly_increasing_timestamps_without_overflow():
    with pytest.raises(ValueError, match="strictly increasing"):
        _track(timestamps_us=np.array([0, 0], dtype=np.int64))
    with pytest.raises(ValueError, match="strictly increasing"):
        _track(timestamps_us=np.array([33333, 0], dtype=np.int64))
    with pytest.raises(ValueError, match="overflows int64"):
        _track(timestamps_us=np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max]))


def test_dto_requires_proper_rotations_on_valid_rows():
    bad = np.tile(np.eye(3), (2, 1, 1))
    bad[0, 0, 0] = 1.01
    with pytest.raises(ValueError, match="proper rotations"):
        _track(palm_rotations_world=bad)
    reflected = np.tile(np.eye(3), (2, 1, 1))
    reflected[0, 0, 0] = -1.0
    with pytest.raises(ValueError, match="proper rotations"):
        _track(palm_rotations_world=reflected)
    # Invalid rows may hold non-rotation padding, as before.
    padded = np.tile(np.eye(3), (2, 1, 1))
    padded[1] = np.nan
    _track(palm_rotations_world=padded)
