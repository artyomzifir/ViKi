"""RQ3.5 weight-override validation and deterministic grid enumeration."""
import itertools
import math

WEIGHT_FIELDS = ('position', 'orientation', 'velocity', 'acceleration', 'posture')
ABBREVIATIONS = {'position': 'pos', 'orientation': 'ori', 'velocity': 'vel',
                 'acceleration': 'acc', 'posture': 'post'}


def validate_weights(values=None):
    """Return explicit BatchWeights overrides; reject unknown or invalid values."""
    result = dict(values or {})
    unknown = set(result) - set(WEIGHT_FIELDS)
    if unknown:
        raise ValueError(f'unknown cost weights: {sorted(unknown)}')
    for name, value in result.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'cost weight {name} must be finite and non-negative')
    if result.get('position', 1.0) == 0.0 and result.get('orientation', 0.01) == 0.0:
        raise ValueError('position and orientation weights cannot both be zero')
    return result


def grid_combinations(spec):
    """Expand a weight-grid spec into ordered (combo_id, overrides) pairs."""
    grid = spec.get('grid', {})
    if not grid:
        raise ValueError('weight grid is empty')
    unknown = set(grid) - set(WEIGHT_FIELDS)
    if unknown:
        raise ValueError(f'unknown cost weights in grid: {sorted(unknown)}')
    axes = list(grid)
    for name in axes:
        values = grid[name]
        if not isinstance(values, list) or not values:
            raise ValueError(f'grid axis {name} must be a non-empty list')
        validate_weights({name: values[0]})
    combinations = []
    seen = set()
    for values in itertools.product(*(grid[name] for name in axes)):
        overrides = validate_weights(dict(zip(axes, values)))
        combo_id = '-'.join(f'{ABBREVIATIONS[name]}{value:.6g}' for name, value in zip(axes, values))
        if combo_id in seen:
            raise ValueError(f'duplicate grid combination: {combo_id}')
        seen.add(combo_id)
        combinations.append(dict(combo_id=combo_id, weight_overrides=overrides))
    return combinations
