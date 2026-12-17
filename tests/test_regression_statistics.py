import numpy as np
import pytest
import torch

from exaonetabular._inference.assemble import assemble_regression
from exaonetabular._inference.data.regression import (
    QUANTILES,
    TargetTransform,
    real_targets,
    standardize_pool,
)


def test_standardize_pool_uses_population_statistics_and_unit_scale_for_constant():
    pool = np.array([1.0, 3.0, 7.0, 9.0])
    (center, scale), values = standardize_pool(pool, torch.device("cpu"))
    assert center == pytest.approx(pool.mean())
    assert scale == pytest.approx(pool.std(ddof=0))
    np.testing.assert_allclose(values, (pool - center) / scale, rtol=1e-6)

    scale, values = standardize_pool(np.full(4, 7.0), torch.device("cpu"))
    assert scale == (7.0, 1.0)
    assert torch.count_nonzero(values) == 0

    near_constant = np.array([1.0, np.nextafter(1.0, 2.0)])
    (_, scale), _ = standardize_pool(near_constant, torch.device("cpu"))
    assert scale == 1.0


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 1j, "unknown"])
def test_regression_target_rejects_nonreal_or_nonfinite_values(value):
    with pytest.raises(ValueError, match="regression targets"):
        real_targets(np.array([value]))


def test_regression_readout_averages_all_members_without_trimming():
    rng = np.random.default_rng(7)
    scores = rng.standard_normal((8, 150, QUANTILES)).astype(np.float32)
    # Asymmetric outliers make the answer sensitive to the aggregation order.
    scores[0, :, : QUANTILES // 2] += 100
    scores[1, :, QUANTILES // 2 :] -= 50
    transforms = [TargetTransform(12.5, 3.0, (-1) ** i) for i in range(len(scores))]
    aligned = np.stack([
        transform.center + transform.sign * transform.scale * values.astype(np.float64)
        for transform, values in zip(transforms, scores, strict=True)
    ])
    expected = aligned.mean(axis=2).mean(axis=0)
    actual = assemble_regression(torch.from_numpy(scores), transforms)
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (150,)

    scores[7, -1, -1] = np.nan
    with pytest.raises(FloatingPointError, match="non-finite regression quantiles"):
        assemble_regression(torch.from_numpy(scores), transforms)
