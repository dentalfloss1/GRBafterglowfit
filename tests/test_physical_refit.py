import contextlib
import copy
import io
import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import emcee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from grbfit.artifacts import write_posterior_samples
from grbfit.fit import log_likelihood, make_model, to_sampling_value
from grbfit.physical import (
    CONTOUR_WARNING, REGIMES, derive_physical_posterior, main, plot_physical_corner,
)
from grbfit.physical_refit import (
    PhysicalTarget, initialize_walkers, make_physical_sampler, refit_eligibility,
    reload_fit_data, run_physical_refit,
)
from test_physical import synthetic


def case(k=0, regime="slow", jet=False, fixed_p=True, fixed_jet=False):
    samples, keys, metadata, physical = synthetic(k, regime, jet=jet)
    fixed = metadata["fixed_params"]
    if fixed_p:
        fixed["p"] = 2.2
        samples = np.delete(samples, keys.index("p"), axis=1)
        keys.remove("p")
    if fixed_jet:
        fixed["t_j"] = samples[0, keys.index("t_j")]
        samples = np.delete(samples, keys.index("t_j"), axis=1)
        keys.remove("t_j")
    cfg = metadata["config"]
    cfg["burst"].update(t0_rev=cfg["burst"]["t0"], fitstart=0)
    cfg["data"] = {"radio_file": "measurements.csv"}
    cfg["fit"].update(
        param_keys=keys.copy(), fixed_params=fixed.copy(), max_rest_freq=1e20,
        bounds={key: ([2.01, 3.] if key == "p" else [samples[0, i]*1e-4, samples[0, i]*1e4])
                for i, key in enumerate(keys)},
        mcmc_mode="fixed", nwalkers=16, burn_in=10, nsteps=30,
    )
    metadata["parameter_units"] = {key: "dimensionless" for key in keys + list(fixed)}
    return samples, keys, metadata, physical


def target_for(samples, keys, metadata):
    cfg = metadata["config"]
    x = (np.full(9, cfg["burst"]["t0"]), np.logspace(-1, 9, 9))
    y = make_model(cfg)(samples[0], x)
    return PhysicalTarget(cfg, keys, metadata["fixed_params"], x, y, y*.2, None, z=1., distance_cm=1e28)


def converted(samples, keys, metadata):
    return derive_physical_posterior(samples, keys, metadata, distance_cm=1e28)


class PhysicalTargetTests(unittest.TestCase):
    def test_roundtrips_and_full_jacobian_including_p_and_geometry(self):
        for k in (0, 2):
            for regime in REGIMES:
                for jet in (False, True):
                    with self.subTest(k=k, regime=regime, jet=jet):
                        samples, keys, metadata, _ = case(k, regime, jet, fixed_p=False)
                        target = target_for(samples, keys, metadata)
                        derived, _, _, _ = converted(samples, keys, metadata)
                        q = np.r_[np.log10(derived[0, :len(target.physical_keys)]), 2.2]
                        theta, jac = target.map_branch(q, regime)
                        np.testing.assert_allclose(theta, samples[0], rtol=1e-11)
                        numerical = []
                        for i in range(len(q)):
                            delta = np.zeros(len(q))
                            delta[i] = 1e-5
                            rows = []
                            for sign in (1, -1):
                                mapped = target.map_branch(q + sign*delta, regime)[0]
                                rows.append([to_sampling_value(key, v) for key, v in zip(keys, mapped)])
                            numerical.append((np.array(rows[0])-rows[1])/(2e-5))
                        self.assertAlmostEqual(jac, np.linalg.slogdet(np.array(numerical).T)[1], places=7)

    def test_fixed_jet_domain_and_likelihood_with_upper_limits(self):
        samples, keys, metadata, _ = case(jet=True, fixed_jet=True)
        target = target_for(samples, keys, metadata)
        derived, _, _, _ = converted(samples, keys, metadata)
        q = np.log10(derived[0, :4])
        self.assertNotIn("theta_j_rad", target.sampling_keys)
        target.upper = (target.x, target.y*1.5, target.y*.5)
        branches = target.branches(q)
        expected = logsumexp([log_likelihood(theta, target.model, target.x, target.y, target.err, target.upper)
                              + target.map_branch(q, regime)[1] for regime, theta, _ in branches])
        self.assertAlmostEqual(target(q), expected)
        bad = q.copy()
        bad[2:4] = np.log10([.6, .6])
        self.assertEqual(target(bad), -np.inf)
        target.fixed["t_j"] = target.t0
        self.assertEqual(target(q), -np.inf)

    def test_original_bounds_and_nuisance_correlations(self):
        samples, keys, metadata, _ = case()
        cfg = metadata["config"]
        cfg["model"].update(type="forward_reverse", reverse_shell="thick")
        extras = {"f0_rev": 1e-5, "nua0_rev": 1., "num0_rev": 10., "nuc0_rev": 1e7,
                  "extcorr_1": 2.}
        from grbfit.extinction import PARAMETER_PREFIX
        correction_key = PARAMETER_PREFIX + "1"
        extras[correction_key] = extras.pop("extcorr_1")
        cfg["fit"]["extinction_bands"] = {correction_key: 1e5}
        cfg["fit"]["extinction_correction_bounds"] = [1, 10]
        for key, value in extras.items():
            keys.append(key)
            samples = np.column_stack([samples, [value, value*1.01]])
            cfg["fit"]["bounds"][key] = [value*.1, value*10]
        cfg["fit"]["param_keys"] = keys.copy()
        target = target_for(samples, keys, metadata)
        derived, _, status, _ = converted(samples, keys, metadata)
        q = np.r_[np.log10(derived[0, :4]), np.log10(samples[0, 4:])]
        theta, jac = target.map_branch(q, "slow")
        np.testing.assert_allclose(theta, samples[0], rtol=1e-11)
        self.assertAlmostEqual(target(q), log_likelihood(theta, target.model, target.x, target.y, target.err)+jac)
        pos = initialize_walkers(target, samples, derived, status, 16, np.random.default_rng(1))
        self.assertTrue(emcee.ensemble.walkers_independent(pos))
        self.assertTrue(np.isfinite([target(row) for row in pos]).all())
        target.bounds[0] = [-20, -19]
        self.assertEqual(target(q), -np.inf)

    def test_spectral_overlap_is_summed(self):
        samples, keys, metadata, _ = case()
        target = target_for(samples, keys, metadata)
        # Exercise non-injective mappings without assuming that a particular
        # prescription's branch normalizations actually overlap.
        with patch.object(target, "map_branch", side_effect=[(samples[0], .2), (samples[1], .7), None]), patch(
            "grbfit.physical_refit.log_likelihood", side_effect=[-1., -2.]
        ):
            self.assertAlmostEqual(target(np.array([52., 0., -1., -1.])), logsumexp([-.8, -1.3]))

    def test_empty_or_nonfinite_initialization_reports_failure(self):
        samples, keys, metadata, _ = case()
        target = target_for(samples, keys, metadata)
        derived, _, status, _ = converted(samples, keys, metadata)
        with self.assertRaisesRegex(ValueError, "No valid"):
            initialize_walkers(target, samples, derived, np.full(2, "invalid"), 16, np.random.default_rng(1))
        target.bounds[:] = [-100, -99]
        with self.assertRaisesRegex(ValueError, "No initial"):
            initialize_walkers(target, samples, derived, status, 16, np.random.default_rng(1))

    def test_sampling_matches_independent_observable_posterior(self):
        # A Gaussian likelihood in observable sampling coordinates has exact
        # independent posterior draws under the original uniform log prior.
        # Compare those transformed draws with actual emcee physical sampling.
        for jet, crossing in ((True, False), (False, True)):
            with self.subTest(jet=jet, crossing=crossing):
                samples, keys, metadata, _ = case(jet=jet)
                mu = np.log10(samples[0])
                sigma = .07 if jet else .15
                if crossing:
                    mu[1:3] = np.mean(mu[1:3])
                rng = np.random.default_rng(41)
                reference = 10**rng.normal(mu, sigma, (5000, len(keys)))
                physical, _, status, report = converted(reference, keys, metadata)
                target = target_for(samples, keys, metadata)

                def gaussian(theta, *args):
                    return -.5*np.sum(((np.log10(theta)-mu)/sigma)**2)

                with patch("grbfit.physical_refit.log_likelihood", side_effect=gaussian):
                    pos = initialize_walkers(target, reference, physical, status, 24, rng)
                    sampler = make_physical_sampler(24, target)
                    sampler.random_state = np.random.RandomState(42).get_state()
                    state = sampler.run_mcmc(pos, 300)
                    sampler.reset()
                    sampler.run_mcmc(state, 2000 if crossing else 1000)
                    actual = sampler.get_chain(flat=True)
                    expected = np.log10(physical[status == "valid", :len(target.physical_keys)])
                    scale = np.std(expected, axis=0)
                    np.testing.assert_allclose(np.mean(actual, axis=0)/scale,
                                               np.mean(expected, axis=0)/scale, rtol=0, atol=.2)
                    np.testing.assert_allclose(np.percentile(actual, [16, 84], axis=0)/scale,
                                               np.percentile(expected, [16, 84], axis=0)/scale, rtol=0, atol=.25)
                    # Compare CDFs too: a median in the gap between nearly equal
                    # modes is unstable even for independent reference draws.
                    for column in range(actual.shape[1]):
                        grid = np.percentile(expected[:, column], np.arange(5, 100, 5))
                        cdf = np.mean(actual[:, column, None] <= grid, axis=0)
                        np.testing.assert_allclose(cdf, np.arange(.05, 1, .05), rtol=0, atol=.08)
                    if crossing:
                        self.assertGreater(report["regime_counts"]["slow"], 1000)
                        self.assertGreater(report["regime_counts"]["self_absorbed_slow"], 1000)
                        selected = actual[::25]
                        slow_fraction = np.mean([target.map_branch(q, "slow") is not None for q in selected])
                        self.assertAlmostEqual(slow_fraction, .5, delta=.1)


class RefitWorkflowTests(unittest.TestCase):
    def test_capture_exact_warning_and_cleanup_even_on_error(self):
        samples, keys, metadata, _ = case()
        derived, names, status, _ = converted(samples, keys, metadata)
        logger = logging.getLogger()
        logging.basicConfig()
        original_handlers = logger.handlers[:]

        def fake_corner(*args, **kwargs):
            logging.warning(CONTOUR_WARNING)
            return plt.figure()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"corner.png"
            rows, flags = np.tile(derived, (250, 1)), np.tile(status, 250)
            with patch("grbfit.physical.corner.corner", side_effect=fake_corner):
                self.assertTrue(plot_physical_corner(rows, names, flags, path))
            with patch("grbfit.physical.corner.corner", side_effect=ValueError("plot failed")):
                with self.assertRaisesRegex(ValueError, "plot failed"):
                    plot_physical_corner(rows, names, flags, path)
            self.assertEqual(logger.handlers, original_handlers)
            with patch("grbfit.physical.corner.corner", side_effect=lambda *a, **kw: (logging.warning("unrelated"), plt.figure())[1]):
                self.assertFalse(plot_physical_corner(rows, names, flags, path))
            # A real sparse plot does not attempt contours or trigger the fallback.
            self.assertFalse(plot_physical_corner(derived, names, status, path))

    def test_trigger_optout_ineligibility_failure_and_no_retry(self):
        samples, keys, metadata, _ = case()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            source = Path(directory)/"input.npz"
            write_posterior_samples(metadata["config"], samples, {"thin": 1}, source)
            original = source.read_bytes()
            for warning, extra, expected in ((False, [], "not_triggered"),
                                             (True, ["--no-refit"], "skipped"), (True, [], "completed")):
                with patch("grbfit.physical.plot_physical_corner", return_value=warning), patch(
                    "grbfit.physical_refit.run_physical_refit",
                    return_value={"converged": False, "contour_warning": True, "warnings": ["unresolved"]},
                ) as run:
                    main([str(source), "--output-dir", directory, "--distance-cm", "1e28", *extra])
                    self.assertEqual(run.call_count, int(expected == "completed"))
                    report = json.loads((Path(directory)/"physical_summary.json").read_text())
                    self.assertEqual(report["refit"]["outcome"], expected)
            with patch("grbfit.physical.plot_physical_corner", return_value=True):
                main([str(source), "--output-dir", directory, "--distance-cm", "1e28"])
            report = json.loads((Path(directory)/"physical_summary.json").read_text())
            self.assertEqual(report["refit"]["outcome"], "failed")
            self.assertIn("unavailable", report["refit"]["reason"])
            self.assertEqual(source.read_bytes(), original)
            with np.load(Path(directory)/"physical_samples.npz") as archive:
                self.assertEqual(archive["source_sample_index"].tolist(), [0, 1])
                self.assertEqual(json.loads(archive["metadata_json"].item()), report)
            for key in keys:
                self.assertIn(key, refit_eligibility([k for k in keys if k != key]))
            cfg = copy.deepcopy(metadata["config"])
            cfg["fit"]["fixed_params"][keys[0]] = samples[0, 0]
            cfg["fit"]["param_keys"] = keys[1:]
            write_posterior_samples(cfg, samples[:, 1:], {"thin": 1}, source)
            with patch("grbfit.physical.plot_physical_corner", return_value=True), patch(
                "grbfit.physical_refit.run_physical_refit"
            ) as run:
                main([str(source), "--output-dir", directory, "--distance-cm", "1e28", "--allow-fixed-observables"])
                run.assert_not_called()
                self.assertEqual(json.loads((Path(directory)/"physical_summary.json").read_text())["refit"]["outcome"], "skipped")

    def test_reload_paths_archived_selection_and_upper_limits(self):
        _, _, metadata, _ = case()
        original = copy.deepcopy(metadata)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            frame = pd.DataFrame({"obsdate": [1., 2., 3.], "freq": [10., 20., 30.],
                                  "flux": [100., -1., 200.], "err": [10., -1., 20.], "rms": [1., 2., 1.]})
            frame.to_csv(root/"measurements.csv", index=False)
            cfg, x, y, err, upper = reload_fit_data(metadata, root/"archive.npz")
            np.testing.assert_allclose(y, [1e-4, 2e-4])
            np.testing.assert_allclose(upper[1], [6e-6])
            self.assertEqual(metadata, original)
            self.assertEqual(cfg["data"]["radio_file"], str(root/"measurements.csv"))
            reload_fit_data(metadata, root/"moved/archive.npz", data_dir=root)
            metadata["config"]["data"]["radio_file"] = str(root/"measurements.csv")
            reload_fit_data(metadata, root/"moved/archive.npz")
            metadata["config"]["data"]["other_file"] = "missing.csv"
            with self.assertRaisesRegex(ValueError, "unavailable"):
                reload_fit_data(metadata, root/"archive.npz")

    def test_real_contour_warning_reloads_data_and_refits_once(self):
        samples, keys, metadata, _ = case()
        metadata["config"]["fit"]["nsteps"] = 40
        target = target_for(samples, keys, metadata)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            pd.DataFrame({"obsdate": target.x[0], "freq": target.x[1],
                          "flux": target.y*1e6, "err": target.err*1e6, "rms": 0.}).to_csv(
                root/"measurements.csv", index=False)
            source = root/"posterior.npz"
            write_posterior_samples(metadata["config"], np.repeat(samples[:1], 600, axis=0), {"thin": 1}, source)
            original = source.read_bytes()
            with patch("grbfit.physical_refit.run_physical_refit", wraps=run_physical_refit) as refit:
                main([str(source), "--output-dir", str(root/"results"), "--distance-cm", "1e28"])
                self.assertEqual(refit.call_count, 1)
            self.assertEqual(source.read_bytes(), original)
            conversion = json.loads((root/"results/physical_summary.json").read_text())
            self.assertTrue(conversion["refit"]["triggered"])
            self.assertEqual(conversion["refit"]["outcome"], "completed")
            self.assertEqual(conversion["valid_draws"], 600)
            result = json.loads((root/"results/physical_refit/physical_summary.json").read_text())
            self.assertEqual(result["detection_count"], 9)
            self.assertEqual(result["valid_draws"], 640)
            self.assertFalse(result["converged"])
            self.assertEqual((root/"results/physical_refit/physical_corner.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_actual_refit_preserves_conversion_and_saves_unthinned_draws(self):
        samples, keys, metadata, _ = case(jet=True)
        target = target_for(samples, keys, metadata)
        derived, names, status, report = converted(samples, keys, metadata)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory)/"physical_refit"
            with patch("grbfit.physical_refit.reload_fit_data", return_value=(metadata["config"], target.x, target.y, target.err, None)), patch(
                "grbfit.physical_refit.plot_physical_corner", return_value=True
            ) as plot:
                result = run_physical_refit(samples, keys, metadata, derived, status, report,
                                            Path(directory)/"input.npz", output, rng=np.random.default_rng(12))
            self.assertEqual(plot.call_count, 1)
            self.assertFalse(result["converged"])
            self.assertTrue(result["contour_warning"])
            self.assertEqual(result["geometry"], "sampled")
            with np.load(output/"physical_samples.npz", allow_pickle=False) as archive:
                self.assertNotIn("source_sample_index", archive.files)
                self.assertEqual(archive["samples"].shape, (16*30, 7))
                self.assertEqual(archive["sampling_chain"].shape, (30, 16, 5))
                np.testing.assert_allclose(archive["samples"][:, :5], 10**archive["sampling_chain"].reshape(-1, 5), rtol=1e-10)
                self.assertEqual(json.loads(archive["metadata_json"].item()), result)
            self.assertEqual(report["format"], "grbfit.physical_posterior")


if __name__ == "__main__":
    unittest.main()
