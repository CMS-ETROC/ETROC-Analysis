"""The step-12 mixture fit (core/bootstrap.py, GMM_CLASS) gives the same numbers as sklearn's GaussianMixture.

On the library versions in bootstrap.FAST_GMM_VERSIONS (those of LCG_104a and LCG_104d) GMM_CLASS is the faster
GaussianMixture1D, and every fitted quantity must be bitwise equal to sklearn's for the same data and seed. On any
other versions GMM_CLASS is sklearn's own class and the comparisons hold trivially.

Run from TestBeam/condor_at_lxplus/:  python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy
import sklearn
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import bootstrap  # noqa: E402

fast_only = pytest.mark.skipif(not bootstrap.FAST_GMM, reason='GaussianMixture1D is used only on the pinned versions')


def pair_differences(n, seed, n_features=1):
    """TOA differences in ps shaped like a step-12 sample: a ~50 ps core and a wider tail."""
    rng = np.random.default_rng(seed)
    n_core = int(0.85 * n)
    core = rng.normal(15.0, 50.0, (n_core, n_features))
    tail = rng.normal(40.0, 140.0, (n - n_core, n_features))
    return np.concatenate([core, tail])


def fit(cls, X, n_comp, seed):
    return cls(n_components=n_comp, n_init=3, tol=bootstrap.GMM_TOL, max_iter=bootstrap.GMM_MAX_ITER,
               reg_covar=bootstrap.GMM_REG_COVAR, random_state=seed).fit(X)


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def assert_same_fit(new, ref, X):
    for attr in ('weights_', 'means_', 'covariances_', 'precisions_cholesky_', 'precisions_'):
        assert same_bits(getattr(new, attr), getattr(ref, attr)), attr
    assert (new.n_iter_, new.converged_) == (ref.n_iter_, ref.converged_)
    assert same_bits(new.lower_bound_, ref.lower_bound_)
    assert same_bits(new.score_samples(X), ref.score_samples(X))
    assert same_bits(new.predict_proba(X), ref.predict_proba(X))
    assert same_bits(new.bic(X), ref.bic(X))


def test_class_follows_the_library_versions():
    pinned = tuple(v for _, v in bootstrap.FAST_GMM_VERSIONS)
    assert bootstrap.FAST_GMM == ((np.__version__, scipy.__version__, sklearn.__version__) == pinned)
    assert bootstrap.GMM_CLASS is (bootstrap.GaussianMixture1D if bootstrap.FAST_GMM else GaussianMixture)


@pytest.mark.parametrize('n', [300, 1499, 20000])
@pytest.mark.parametrize('n_comp', [1, 2, 3])
def test_same_fit_as_sklearn(n, n_comp):
    X = pair_differences(n, seed=n)
    assert_same_fit(fit(bootstrap.GMM_CLASS, X, n_comp, seed=7), fit(GaussianMixture, X, n_comp, seed=7), X)


@pytest.mark.parametrize('n', [300, 5000])
def test_step12_fit_unchanged(n, monkeypatch):
    """fit_gmm_and_get_fwhm (unseeded in production, so seeded here through numpy's global state) returns the
    same FWHM, KS distance and KS p-value with GMM_CLASS as with sklearn's class."""
    data = pair_differences(n, seed=11 * n).ravel()
    np.random.seed(5)
    new = bootstrap.fit_gmm_and_get_fwhm(data)
    monkeypatch.setattr(bootstrap, 'GMM_CLASS', GaussianMixture)
    np.random.seed(5)
    ref = bootstrap.fit_gmm_and_get_fwhm(data)
    assert same_bits(new, ref)
    assert new[0] > 0


def test_class_is_plain_sklearn_off_the_pinned_versions(monkeypatch):
    """Off the pinned versions the private sklearn helpers are not imported, and GaussianMixture1D used directly
    must still fit (as sklearn's class) rather than fail on the missing names."""
    monkeypatch.setattr(bootstrap, 'FAST_GMM', False)
    monkeypatch.delattr(bootstrap, '_compute_precision_cholesky', raising=False)
    monkeypatch.delattr(bootstrap, '_compute_log_det_cholesky', raising=False)
    X = pair_differences(1000, seed=4)
    assert_same_fit(fit(bootstrap.GaussianMixture1D, X, 2, seed=7), fit(GaussianMixture, X, 2, seed=7), X)


@fast_only
def test_two_features_go_to_sklearn():
    X = pair_differences(2000, seed=3, n_features=2)
    assert_same_fit(fit(bootstrap.GaussianMixture1D, X, 2, seed=7), fit(GaussianMixture, X, 2, seed=7), X)


@fast_only
@pytest.mark.parametrize('bad', [0.0, -1.0, np.inf, np.nan])
def test_bad_covariance_raises_as_sklearn(bad):
    cov = np.array([[[25.0]], [[bad]]])
    with pytest.raises(ValueError):
        bootstrap._precision_cholesky_1d(cov)
