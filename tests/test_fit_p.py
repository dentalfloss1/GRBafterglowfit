import csv
import copy
import os
import tempfile
import unittest
from importlib import resources

import numpy as np
import yaml

from grbfit.artifacts import build_model_fit_artifact
from grbfit.detectability import _config_and_theta_from_artifact
from grbfit.fit import (
    build_param_vector,
    evaluate_model_components,
    make_model,
    uses_log10_sampling,
)
from grbfit.models import forward_model, forward_reverse_model
from grbfit.run import normalize_config, write_standardized_fit_csv


def template_config():
    cfg = yaml.safe_load(resources.files("grbfit").joinpath("config_template.yaml").read_text())
    for key, value in cfg["fit"]["initial_guess"].items():
        if value is not None:
            cfg["fit"]["bounds"][key] = [value, value]
    cfg["fit"]["initial_guess"]["f0"] = 1e-3
    cfg["fit"]["bounds"]["f0"] = [1e-4, 1e-2]
    return cfg


class FitPTests(unittest.TestCase):
    def test_new_and_legacy_defaults_keep_p_fixed_and_flux_unchanged(self):
        cfg = normalize_config(template_config())
        keys, _, _ = build_param_vector(cfg)
        self.assertNotIn("p", keys)
        self.assertEqual(cfg["fit"]["fixed_params"]["p"], 2.2)

        legacy = template_config()
        del legacy["fit"]["initial_guess"]["p"]
        del legacy["fit"]["bounds"]["p"]
        legacy["model"]["p"] = 2.35
        direct_keys, _, _ = build_param_vector(copy.deepcopy(legacy))
        self.assertNotIn("p", direct_keys)
        legacy = normalize_config(legacy)
        legacy_keys, _, _ = build_param_vector(legacy)
        self.assertNotIn("p", legacy_keys)
        self.assertEqual(legacy["fit"]["fixed_params"]["p"], 2.35)

        fixed_artifact = build_model_fit_artifact(cfg, np.array([[1e-3]]), {})
        self.assertEqual(fixed_artifact["fit"]["parameters"]["p"]["status"], "fixed")
        self.assertEqual(fixed_artifact["model"]["p"], 2.2)

        ivar = (np.array([1.0, 2.0]), np.array([1e3, 1e3]))
        params = cfg["fit"]["initial_guess"]
        expected = forward_model(
            ivar, params["f0"], params["nua_0"], params["num_0"],
            params["nuc_0"], cfg["model"]["k"], cfg["burst"]["t0"], 2.2,
        )
        np.testing.assert_allclose(make_model(cfg)(np.array([params["f0"]]), ivar), expected)

    def test_fitted_p_is_linear_and_reaches_both_models_and_components(self):
        ivar = (np.array([1.0, 2.0]), np.array([1e3, 1e3]))
        for model_type in ("forward_only", "forward_reverse"):
            cfg = template_config()
            cfg["model"]["type"] = model_type
            cfg["model"]["apply_fs_absorption"] = True
            cfg["fit"]["bounds"]["p"] = [2.0, 3.0]
            cfg = normalize_config(cfg)
            keys, p0, bounds = build_param_vector(cfg)
            self.assertFalse(uses_log10_sampling("p"))
            self.assertEqual(p0[keys.index("p")], 2.2)
            np.testing.assert_allclose(bounds[keys.index("p")], [2.0, 3.0])

            theta_low = np.array([1e-3, 2.1])
            theta_high = np.array([1e-3, 2.8])
            model = make_model(cfg)
            low = model(theta_low, ivar)
            high = model(theta_high, ivar)
            self.assertFalse(np.allclose(low, high, rtol=1e-6, atol=0))
            params = cfg["fit"]["initial_guess"]
            if model_type == "forward_only":
                expected = forward_model(
                    ivar, params["f0"], params["nua_0"], params["num_0"],
                    params["nuc_0"], cfg["model"]["k"], cfg["burst"]["t0"], 2.8,
                )
            else:
                expected = forward_reverse_model(
                    ivar, params["f0"], params["f0_rev"], params["nua0_rev"],
                    params["num0_rev"], params["nuc0_rev"], params["nua_0"],
                    params["num_0"], params["nuc_0"], cfg["model"]["k"],
                    cfg["burst"]["t0"], cfg["burst"]["t0_rev"], 2.8,
                    apply_fs_absorption=True,
                )
            np.testing.assert_allclose(high, expected)
            components = evaluate_model_components(cfg, theta_high, ivar)
            np.testing.assert_allclose(components["total"], high)

    def test_config_conflict_and_outside_bounds_are_rejected(self):
        cfg = template_config()
        cfg["model"]["p"] = 2.4
        with self.assertRaisesRegex(ValueError, "must agree"):
            normalize_config(cfg)

        cfg = template_config()
        cfg["fit"]["bounds"]["p"] = [2.5, 3.0]
        with self.assertRaisesRegex(ValueError, "Initial guess for 'p'"):
            build_param_vector(normalize_config(cfg))

    def test_outputs_and_detectability_reconstruct_fitted_p(self):
        cfg = template_config()
        cfg["fit"]["bounds"]["p"] = [2.0, 3.0]
        cfg = normalize_config(cfg)
        keys, _, _ = build_param_vector(cfg)
        self.assertEqual(keys, ["f0", "p"])
        samples = np.array([[1e-3, 2.2], [1e-3, 2.4], [1e-3, 2.6]])
        artifact = build_model_fit_artifact(cfg, samples, {})
        self.assertEqual(artifact["fit"]["parameters"]["p"]["status"], "fitted")
        self.assertEqual(artifact["model"]["p"], 2.4)
        ivar = (np.array([1.0]), np.array([1e3]))
        expected = make_model(cfg)(np.array([1e-3, 2.4]), ivar)
        restored_cfg, theta = _config_and_theta_from_artifact(copy.deepcopy(artifact))
        np.testing.assert_allclose(
            evaluate_model_components(restored_cfg, theta, ivar)["total"],
            expected,
        )

        goodness = {"redchisq": 1.0, "DOF": 1, "AIC": 2.0, "BIC": 3.0}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "fit_summary.csv")
            write_standardized_fit_csv(cfg, samples, goodness, path)
            with open(path, newline="") as handle:
                row = next(csv.DictReader(handle))
        self.assertEqual(float(row["p"]), 2.4)
        self.assertGreater(float(row["perrneg"]), 0)
        self.assertGreater(float(row["perrpos"]), 0)


if __name__ == "__main__":
    unittest.main()
