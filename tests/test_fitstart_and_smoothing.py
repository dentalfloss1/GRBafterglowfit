"""Regression tests for the start-time cut and the break-smoothing setting.

Both guard against silent model/selection changes:

* ``burst.fitstart`` used to be applied only inside the redshift-dependent
  branches of ``prepare_fit_data``, so a config without ``burst.z`` quietly
  fitted the early steep-decay and flare data the cut was meant to remove.
* The smoothness of every spectral break was hard-coded to 0.2 with no way to
  change or record it. It is degenerate with the fitted break frequencies, so
  it is a model choice that belongs in the config and in the saved artifacts.
"""
import copy
import unittest
import warnings

import numpy as np
import pandas as pd

from grbfit.data import prepare_fit_data
from grbfit.fit import build_param_vector, make_model
from grbfit.models import DEFAULT_BREAK_SMOOTHING, forward_model
from grbfit.run import normalize_config


def _frame():
    return pd.DataFrame({
        "obsdate": [0.001, 0.01, 1.0, 2.0, 5.0],
        "freq": [10., 10., 10., 10., 10.],
        "flux": [5000., 2000., 100., 80., 50.],
        "err": [100., 100., 10., 8., 5.],
        "rms": [50., 50., 5., 4., 3.],
        "instrument": ["radio"] * 5,
    })


BASE_CFG = {
    "burst": {"name": "T", "t0": 1.0, "t0_rev": 0.05, "fitstart": 0.5, "z": 5.0},
    "data": {"radio_file": "grbmeas.csv"},
    "model": {"type": "forward_only", "k": 0, "p": 2.2, "reverse_shell": "thick"},
    "fit": {
        "initial_guess": {"p": 2.2, "f0": 5e-3, "nua_0": 80., "num_0": 1e4,
                          "nuc_0": 2e8, "t_j": None},
        "bounds": {"p": [2.2, 2.2], "f0": [1e-8, 10], "nua_0": [1, 1e6],
                   "num_0": [1e-2, 1e9], "nuc_0": [1e6, 1e12], "t_j": [0.05, 1e3]},
        "max_rest_freq": 1e3, "fit_xrt": False, "min_freq": None,
    },
}


class FitStartCutTests(unittest.TestCase):
    def test_fitstart_applies_with_and_without_a_redshift(self):
        for label, drop_z in (("with z", False), ("without z", True)):
            with self.subTest(label):
                cfg = copy.deepcopy(BASE_CFG)
                if drop_z:
                    del cfg["burst"]["z"]
                cfg = normalize_config(cfg)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    (t, _nu), _y, _yerr, _u, _e, _i = prepare_fit_data(_frame(), cfg)
                np.testing.assert_array_equal(np.sort(t), [1.0, 2.0, 5.0])
                self.assertEqual(int((t <= cfg["burst"]["fitstart"]).sum()), 0)

    def test_missing_redshift_warns_that_frequency_cuts_are_inactive(self):
        cfg = copy.deepcopy(BASE_CFG)
        del cfg["burst"]["z"]
        cfg = normalize_config(cfg)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prepare_fit_data(_frame(), cfg)
        messages = [str(w.message) for w in caught]
        self.assertTrue(any("burst.z is not set" in m for m in messages), messages)

    def test_excluded_rows_still_carry_the_early_points(self):
        cfg = normalize_config(copy.deepcopy(BASE_CFG))
        _x, _y, _yerr, _upper, excluded, _inst = prepare_fit_data(_frame(), cfg)
        np.testing.assert_array_equal(np.sort(excluded["obsdate"].values), [0.001, 0.01])


class BreakSmoothingTests(unittest.TestCase):
    def test_default_is_unchanged_and_recorded_in_the_config(self):
        cfg = normalize_config(copy.deepcopy(BASE_CFG))
        self.assertEqual(cfg["model"]["break_smoothing"], DEFAULT_BREAK_SMOOTHING)
        self.assertEqual(DEFAULT_BREAK_SMOOTHING, 0.2)

    def test_configured_value_reaches_the_model(self):
        ivar = (np.array([1.0, 3.0]), np.array([10.0, 1e5]))
        reference = forward_model(ivar, 1e-3, 1e2, 1e4, 1e6, 0, 1.0, 2.2, s=0.5)
        cfg = copy.deepcopy(BASE_CFG)
        cfg["model"]["break_smoothing"] = 0.5
        cfg = normalize_config(cfg)
        keys, p0, _bounds = build_param_vector(cfg)
        theta = np.array([{"f0": 1e-3, "nua_0": 1e2, "num_0": 1e4,
                           "nuc_0": 1e6}[k] for k in keys])
        np.testing.assert_allclose(make_model(cfg)(theta, ivar), reference, rtol=1e-12)

    def test_smoothing_changes_the_spectrum(self):
        ivar = (np.array([1.0]), np.array([3e3]))
        sharp = forward_model(ivar, 1e-3, 1e2, 1e4, 1e6, 0, 1.0, 2.2, s=0.05)
        smooth = forward_model(ivar, 1e-3, 1e2, 1e4, 1e6, 0, 1.0, 2.2, s=0.5)
        self.assertFalse(np.allclose(sharp, smooth))

    def test_default_keyword_matches_the_previous_hard_coded_behaviour(self):
        ivar = (np.array([0.3, 1.0, 8.0]), np.array([5.0, 1e4, 1e8]))
        np.testing.assert_allclose(
            forward_model(ivar, 1e-3, 1e2, 1e4, 1e6, 2, 1.0, 2.2),
            forward_model(ivar, 1e-3, 1e2, 1e4, 1e6, 2, 1.0, 2.2, s=0.2),
            rtol=0, atol=0,
        )

    def test_invalid_values_are_rejected(self):
        for bad in (0, -1.0, float("nan"), "x", None):
            with self.subTest(bad=bad):
                cfg = copy.deepcopy(BASE_CFG)
                cfg["model"]["break_smoothing"] = bad
                with self.assertRaises(ValueError):
                    normalize_config(cfg)

    def test_smoothing_is_not_a_fitted_parameter(self):
        cfg = copy.deepcopy(BASE_CFG)
        cfg["model"]["break_smoothing"] = 0.5
        cfg = normalize_config(cfg)
        keys, _p0, _bounds = build_param_vector(cfg)
        self.assertNotIn("break_smoothing", keys)
        self.assertNotIn("break_smoothing", cfg["fit"]["fixed_params"])


if __name__ == "__main__":
    unittest.main()


class SupportedOrderingGuardTests(unittest.TestCase):
    """Evolution away from t0 must not silently leave the implemented orderings."""

    def test_wind_backward_evolution_into_self_absorbed_fast_cooling_raises(self):
        from grbfit.models import UnsupportedBreakOrderingError, forward_shock_flux
        # Supported (nu_a < nu_m < nu_c) at t0 = 1 d. Going back in a wind nu_c
        # falls and nu_a rises, reaching nu_c < nu_a < nu_m, which has no
        # implemented spectrum.
        with self.assertRaises(UnsupportedBreakOrderingError):
            forward_shock_flux((np.array([1e-4]), np.array([10.0])),
                               1e-3, 1e5, 1e9, 1e6, 2, 1.0, p=2.2)

    def test_supported_states_are_unaffected(self):
        from grbfit.models import forward_shock_flux
        flux = forward_shock_flux((np.array([0.1, 1.0, 10.0]), np.full(3, 10.0)),
                                  1e-3, 1e2, 1e4, 1e6, 0, 1.0, p=2.2)
        self.assertTrue(np.all(np.isfinite(flux)) and np.all(flux > 0))

    def test_guard_is_equivalent_to_membership_of_the_supported_set(self):
        from grbfit.models import (UnsupportedBreakOrderingError,
                                   _check_supported_ordering,
                                   _forward_shock_initial_regime)
        rng = np.random.default_rng(3)
        for _ in range(4000):
            a, m, c = 10 ** rng.uniform(-2, 9, 3)
            try:
                _forward_shock_initial_regime(a, m, c)
                supported = True
            except UnsupportedBreakOrderingError:
                supported = False
            try:
                _check_supported_ordering(a, m, c, "test")
                guard_ok = True
            except UnsupportedBreakOrderingError:
                guard_ok = False
            self.assertEqual(supported, guard_ok, (a, m, c))

    def test_jet_break_arguments_are_keyword_only(self):
        from grbfit.models import forward_shock_flux
        with self.assertRaises(TypeError):
            forward_shock_flux((np.array([1.0]), np.array([10.0])),
                               1e-3, 1e2, 1e4, 1e6, 0, 1.0, None, 2.2)


class EvaluateOrNanTests(unittest.TestCase):
    """Plotting and goodness-of-fit must survive unsupported orderings.

    The posterior is written before the plots and the fit report, so a raise
    during plotting leaves a valid posterior_samples.npz beside a stale
    fitreport.txt and fit_summary.csv -- a silent, hard-to-spot inconsistency.
    Three runs in the GRB sample failed exactly this way.
    """

    def _ivar(self):
        # t = 1e-4 d reaches nu_c < nu_a < nu_m in a wind; 1 d is fine.
        return (np.array([1e-4, 1.0]), np.array([10.0, 10.0]))

    def test_helper_returns_nan_instead_of_raising(self):
        from grbfit.models import forward_model
        from grbfit.run import evaluate_or_nan
        model = lambda theta, ivar: forward_model(
            ivar, 1e-3, 1e5, 1e9, 1e6, 2, 1.0, 2.2)
        out = evaluate_or_nan(model, np.array([]), self._ivar())
        self.assertTrue(np.isnan(out[0]), out)
        self.assertTrue(np.isfinite(out[1]) and out[1] > 0, out)

    def test_helper_is_transparent_when_everything_is_supported(self):
        from grbfit.models import forward_model
        from grbfit.run import evaluate_or_nan
        ivar = (np.array([0.5, 1.0, 5.0]), np.full(3, 10.0))
        model = lambda theta, iv: forward_model(iv, 1e-3, 1e2, 1e4, 1e6, 0, 1.0, 2.2)
        np.testing.assert_allclose(
            evaluate_or_nan(model, np.array([]), ivar), model(None, ivar))

    def test_no_raw_model_calls_remain_outside_the_helper(self):
        import inspect, re
        from grbfit import run as run_module
        source = inspect.getsource(run_module)
        helper = inspect.getsource(run_module.evaluate_or_nan)
        outside = source.replace(helper, "")
        offenders = [line.strip() for line in outside.splitlines()
                     if re.search(r"(?<![\w.])model\(", line)
                     and "make_model" not in line and "def " not in line
                     and "evaluate_or_nan(" not in line]
        self.assertEqual(offenders, [], f"unguarded model calls: {offenders}")
