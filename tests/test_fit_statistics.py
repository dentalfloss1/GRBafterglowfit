import math
import unittest
from unittest.mock import patch

import numpy as np

from grbfit.fit import log_likelihood
from grbfit.run import calculate_goodness_of_fit


def constant_model(value):
    def model(theta, xdata):
        return np.full_like(xdata[0], value, dtype=float)

    return model


class FitStatisticsTests(unittest.TestCase):
    def test_goodness_chi_square_matches_log_likelihood(self):
        cfg = {
            "model": {"type": "forward_only", "k": 2, "p": 2.2},
            "burst": {"t0": 1.0},
            "fit": {
                "param_keys": ["f0"],
                "fixed_params": {
                    "nua_0": 1.0,
                    "num_0": 10.0,
                    "nuc_0": 1e8,
                },
            },
        }
        xdata = (np.array([1.0]), np.array([5.0]))
        ydata = np.array([2.0])
        yerr = np.array([0.2])
        samples = np.array([[1.0]])

        model = constant_model(1.0)
        with patch("grbfit.run.make_model", return_value=model):
            metrics = calculate_goodness_of_fit(cfg, samples, xdata, ydata, yerr)

        self.assertAlmostEqual(
            metrics["chisq"],
            -2.0 * log_likelihood(samples[0], model, xdata, ydata, yerr),
        )

    def test_log10_uncertainty_includes_ln10_factor(self):
        cfg = {
            "model": {"type": "forward_only", "k": 2, "p": 2.2},
            "burst": {"t0": 1.0},
            "fit": {
                "param_keys": ["f0"],
                "fixed_params": {
                    "nua_0": 1.0,
                    "num_0": 10.0,
                    "nuc_0": 1e8,
                },
            },
        }
        xdata = (np.array([1.0]), np.array([5.0]))
        ydata = np.array([2.0])
        yerr = np.array([0.2])
        samples = np.array([[1.0]])

        with patch("grbfit.run.make_model", return_value=constant_model(1.0)):
            metrics = calculate_goodness_of_fit(cfg, samples, xdata, ydata, yerr)
        expected = (
            (math.log10(2.0) - math.log10(1.0))
            / (0.2 / (2.0 * math.log(10.0)))
        ) ** 2

        self.assertAlmostEqual(metrics["chisq"], expected)

    def test_degrees_of_freedom_count_free_parameters_only(self):
        cfg = {
            "model": {"type": "forward_only", "k": 2, "p": 2.2},
            "burst": {"t0": 1.0},
            "fit": {
                "param_keys": ["f0"],
                "fixed_params": {
                    "nua_0": 1.0,
                    "num_0": 10.0,
                    "nuc_0": 1e8,
                    "nuc0_rev": 1e8,
                },
            },
        }
        xdata = (np.array([1.0, 2.0, 3.0]), np.array([5.0, 5.0, 5.0]))
        ydata = np.array([1.0, 1.1, 0.9])
        yerr = np.array([0.1, 0.1, 0.1])
        samples = np.array([[1.0]])

        with patch("grbfit.run.make_model", return_value=constant_model(1.0)):
            metrics = calculate_goodness_of_fit(cfg, samples, xdata, ydata, yerr)

        self.assertEqual(metrics["ndata"], 3)
        self.assertEqual(metrics["nfit"], 1)
        self.assertEqual(metrics["DOF"], 2)


if __name__ == "__main__":
    unittest.main()
