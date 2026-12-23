"""Research manifests and bounded diagnostics must fail visibly on stale inputs."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULES = ROOT / 'experiments/numerical-research'
# Standalone experiment entry points intentionally have no installed package.
sys.path.insert(0, str(MODULES))
design = importlib.import_module('research.design')
storage = importlib.import_module('research.storage')
smoke = importlib.import_module('research.smoke')
cli = importlib.import_module('research.cli')


@pytest.mark.parametrize('rq,expected', [
    (1, {'1.1':1275,'1.2':420,'1.3':140,'1.4':135}),
    (2, {'2.1':384,'2.2':560,'2.3':72}),
    (3, {'3.1-3.3':1456,'3.4':112}),
])
def test_condition_grid(rq, expected):
    from collections import Counter
    rows = design.conditions(rq, ROOT / 'tools/hocap_pnp_plan.json')
    assert Counter(row.series for row in rows) == expected
    assert len({row.key for row in rows}) == len(rows)
    if rq == 1:
        camera_rows = [r for r in rows if r.series == '1.1' and r.episode == design.C5[0]]
        assert len({tuple(dict(r.factors)['cameras']) for r in camera_rows}) == 255
    if rq == 3:
        assert not any(dict(r.factors).get('method') == 'B1' and dict(r.factors).get('ablation') == 'C1' for r in rows)


def test_store_refuses_changed_inputs_and_retains_attempts(tmp_path):
    inp = tmp_path / 'input'
    inp.write_text('v1')
    out = tmp_path / 'out'
    with storage.run_store(out, {'frames':8}, tmp_path, [inp]):
        pass
    with storage.run_store(out, {'frames':8}, tmp_path, [inp]):
        pass
    assert len(json.loads((out / 'manifest.json').read_text())['attempts']) == 2
    inp.write_text('v2')
    with pytest.raises(ValueError, match='different code, inputs or options'):
        with storage.run_store(out, {'frames':8}, tmp_path, [inp]):
            pass


def test_failure_retained_and_changed_during_run_detected(tmp_path):
    inp = tmp_path / 'input'
    inp.write_text('v1')
    with pytest.raises(ValueError, match='changed during run'):
        with storage.run_store(tmp_path / 'out', {}, tmp_path, [inp]):
            inp.write_text('v2')
    m = json.loads((tmp_path / 'out/manifest.json').read_text())
    assert m['status'] == 'failed' and m['attempts'][0]['status'] == 'failed'


def test_metric_measures_error_and_counts_missing():
    ref = np.zeros((2,3,3))
    pred = ref.copy()
    pred[0,0,0] = .010
    pred[1,2] = np.nan
    m = smoke.metric_mm(pred, ref, np.ones((2,3), bool))
    assert m['matched_count'] == 5 and m['reference_count'] == 6
    assert m['mpjpe_mm'] == pytest.approx(2.)
    assert m['coverage'] == pytest.approx(5/6)
    m = smoke.metric_mm(np.full_like(pred, np.nan), ref, np.ones((2,3), bool))
    assert m['mpjpe_mm'] is None and m['coverage'] == 0


def test_bounded_cli_and_no_implicit_work():
    for args in ([], ['--smoke','--frames','33'], ['--smoke','--out',str(ROOT / 'experiments/numerical-research/RQ-1')]):
        with pytest.raises(SystemExit) as exc:
            cli.main(1, args)
        assert exc.value.code == 2


def test_duplicate_episode_selection_rejected(tmp_path):
    for name in ['subject_1_20231025_165502_a','subject_1_20231025_165502_b']:
        (tmp_path / name).mkdir()
    with pytest.raises(ValueError, match='found 2'):
        smoke.episode_path(tmp_path, design.C5[0])


def test_successful_output_reused_but_corruption_rejected(tmp_path):
    out = tmp_path / 'out'
    with storage.run_store(out, {}, tmp_path, []) as manifest:
        storage.write_json(out / 'summary.json', {'value':42})
        manifest['outputs'] = {'summary.json':storage.digest(out / 'summary.json')}
    with storage.run_store(out, {}, tmp_path, []) as manifest:
        assert manifest['attempts'][-1]['reused_outputs']
    (out / 'summary.json').write_text('{}')
    with pytest.raises(ValueError, match='integrity'):
        with storage.run_store(out, {}, tmp_path, []):
            pass


def test_second_writer_rejected(tmp_path):
    with storage.run_store(tmp_path / 'out', {}, tmp_path, []):
        with pytest.raises(ValueError, match='another process'):
            with storage.run_store(tmp_path / 'out', {}, tmp_path, []):
                pass
