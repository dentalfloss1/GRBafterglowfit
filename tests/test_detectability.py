import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from grbfit.artifacts import build_model_fit_artifact
from grbfit.detectability import (
    _format_detectable_duration,
    _preset_for_frequency,
    _threshold_name_for_title,
    build_parser,
    detectable_duration_days,
    fixed_parameter_warnings,
    make_detectability_plot,
)
from grbfit.fit import evaluate_model_components


def example_cfg():
    return {
        "burst": {
            "name": "TEST",
            "t0": 1.0,
            "t0_rev": 0.05,
            "fitstart": 0.01,
            "z": None,
        },
        "model": {
            "type": "forward_reverse",
            "k": 2,
            "p": 2.2,
        },
        "fit": {
            "initial_guess": {
                "f0": 0.001,
                "f0_rev": 0.0005,
                "nua0_rev": 10.0,
                "num0_rev": 500.0,
                "nuc0_rev": 8e8,
                "nua_0": 13.0,
                "num_0": 2e4,
                "nuc_0": 8e8,
                "t_j": None,
            },
            "bounds": {
                "f0": [1e-4, 1],
                "f0_rev": [1e-5, 1],
                "nua0_rev": [1, 50],
                "num0_rev": [10, 1000],
                "nuc0_rev": [8e8, 8e8],
                "nua_0": [1, 100],
                "num_0": [100, 1e5],
                "nuc_0": [8e8, 8e8],
            },
            "param_keys": [
                "f0",
                "f0_rev",
                "nua0_rev",
                "num0_rev",
                "nua_0",
                "num_0",
            ],
            "fixed_params": {
                "nuc0_rev": 8e8,
                "nuc_0": 8e8,
            },
            "max_rest_freq": 2.47e6,
            "fit_xrt": False,
        },
    }


class DetectabilityTests(unittest.TestCase):
    def test_artifact_marks_fitted_and_fixed_parameters(self):
        cfg = example_cfg()
        samples = np.array([
            [0.001, 0.0005, 10.0, 500.0, 13.0, 2e4],
            [0.002, 0.0006, 11.0, 600.0, 14.0, 3e4],
            [0.003, 0.0007, 12.0, 700.0, 15.0, 4e4],
        ])

        artifact = build_model_fit_artifact(cfg, samples, {"redchisq": 1.2})

        self.assertEqual(artifact["fit"]["parameters"]["f0"]["status"], "fitted")
        self.assertEqual(artifact["fit"]["parameters"]["nuc_0"]["status"], "fixed")
        self.assertEqual(artifact["fit"]["parameters"]["f0"]["unit"], "Jy")
        self.assertEqual(artifact["fit"]["parameters"]["nua_0"]["unit"], "GHz")

    def test_detectable_duration_uses_midpoint_flux(self):
        times = np.array([1.0, 2.0, 5.0, 9.0])
        flux = np.array([2.0, 4.0, 8.0, 1.0])

        self.assertEqual(detectable_duration_days(times, flux, 3.0), 7.0)

    def test_detectable_duration_format_marks_lower_bounds(self):
        self.assertEqual(_format_detectable_duration(999.997, True), ">1000")
        self.assertEqual(_format_detectable_duration(123.4, False), "123")

    def test_no_warn_parser_option(self):
        args = build_parser().parse_args(["--no-warn"])

        self.assertTrue(args.no_warn)

    def test_builtin_ska_labels_include_central_frequencies(self):
        expected_frequencies = {
            0.8: "Band 1 (0.8 GHz)",
            1.3: "Band 2 (1.3 GHz)",
            6.55: "Band 5a (6.55 GHz)",
        }

        for freq, expected_frequency in expected_frequencies.items():
            with self.subTest(freq=freq):
                preset = _preset_for_frequency(freq)
                self.assertIn(expected_frequency, preset["threshold1_label"])

    def test_builtin_comparison_labels_include_observing_frequencies(self):
        expected_frequencies = {
            0.8: "MeerKAT (0.8 GHz)",
            1.3: "MeerKAT (1.3 GHz)",
            6.55: "ATCA (5.5 GHz)",
        }

        for freq, expected_frequency in expected_frequencies.items():
            with self.subTest(freq=freq):
                preset = _preset_for_frequency(freq)
                self.assertIn(expected_frequency, preset["threshold2_label"])

    def test_threshold_title_name_omits_frequency_range(self):
        label = r"3$\sigma$ SKA-Mid Band 1 (0.8 GHz)"

        self.assertEqual(_threshold_name_for_title(label), "SKA-Mid Band 1")

    def test_fixed_parameter_warnings_ignore_unaffected_fixed_breaks(self):
        artifact = build_model_fit_artifact(
            example_cfg(),
            np.array([[0.001, 0.0005, 10.0, 500.0, 13.0, 2e4]]),
            {},
        )
        cfg = artifact["config"]
        theta = np.array([
            info["value"] for info in artifact["fit"]["parameters"].values()
        ])
        cfg["fit"]["param_keys"] = list(artifact["fit"]["parameters"].keys())
        cfg["fit"]["fixed_params"] = {}
        times = np.geomspace(0.01, 10.0, num=200)
        freq = 0.8
        freqs = np.full_like(times, freq)
        components = evaluate_model_components(cfg, theta, (times, freqs))

        warnings = fixed_parameter_warnings(
            artifact,
            cfg=cfg,
            theta=theta,
            times=times,
            freq=freq,
            components=components,
        )

        self.assertNotIn(r"$\nu_{c,0}$ = 8e+08 GHz", warnings)
        self.assertNotIn(r"$\nu_{c,0,\mathrm{rev}}$ = 8e+08 GHz", warnings)

    def test_fixed_parameter_warnings_include_affected_fixed_breaks(self):
        artifact = build_model_fit_artifact(
            example_cfg(),
            np.array([[0.001, 0.0005, 10.0, 500.0, 13.0, 2e4]]),
            {},
        )
        cfg = artifact["config"]
        theta = np.array([
            info["value"] for info in artifact["fit"]["parameters"].values()
        ])
        cfg["fit"]["param_keys"] = list(artifact["fit"]["parameters"].keys())
        cfg["fit"]["fixed_params"] = {}
        times = np.geomspace(0.01, 10.0, num=200)
        freq = 1e9
        freqs = np.full_like(times, freq)
        components = evaluate_model_components(cfg, theta, (times, freqs))

        warnings = fixed_parameter_warnings(
            artifact,
            cfg=cfg,
            theta=theta,
            times=times,
            freq=freq,
            components=components,
        )

        self.assertIn(r"$\nu_{c,0}$ = 8e+08 GHz", warnings)

    def test_make_detectability_plot_writes_file(self):
        artifact = build_model_fit_artifact(
            example_cfg(),
            np.array([[0.001, 0.0005, 10.0, 500.0, 13.0, 2e4]]),
            {},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output = os.path.join(tmpdir, "plot.png")
            result = make_detectability_plot(
                artifact,
                freq=0.8,
                threshold1=7.11,
                threshold1_label=r"3$\sigma$ SKA-Mid Band 1",
                threshold2=25.8,
                threshold2_label=r"3$\sigma$ MeerKAT",
                tmin=0.01,
                tmax=10.0,
                npoints=200,
                output=output,
            )

            self.assertTrue(os.path.exists(output))
            self.assertGreater(os.path.getsize(output), 0)
            self.assertFalse(result["fixed_parameter_warnings"])

    def test_make_detectability_plot_uses_plain_microjy_axis_label(self):
        artifact = build_model_fit_artifact(
            example_cfg(),
            np.array([[0.001, 0.0005, 10.0, 500.0, 13.0, 2e4]]),
            {},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output = os.path.join(tmpdir, "plot.png")
            with patch("matplotlib.axes.Axes.set_ylabel") as set_ylabel:
                make_detectability_plot(
                    artifact,
                    freq=0.8,
                    threshold1=7.11,
                    threshold1_label=r"3$\sigma$ SKA-Mid Band 1",
                    threshold2=25.8,
                    threshold2_label=r"3$\sigma$ MeerKAT",
                    tmin=0.01,
                    tmax=10.0,
                    npoints=200,
                    output=output,
                )

        set_ylabel.assert_called_once_with(r"$\mu Jy/BM$")

    def test_make_detectability_plot_emphasizes_ska_line_over_grid(self):
        artifact = build_model_fit_artifact(
            example_cfg(),
            np.array([[0.001, 0.0005, 10.0, 500.0, 13.0, 2e4]]),
            {},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output = os.path.join(tmpdir, "plot.png")
            with patch("matplotlib.axes.Axes.axhline") as axhline, patch(
                "matplotlib.axes.Axes.grid"
            ) as grid:
                make_detectability_plot(
                    artifact,
                    freq=0.8,
                    threshold1=7.11,
                    threshold1_label=r"3$\sigma$ SKA-Mid Band 1 (0.8 GHz)",
                    threshold2=25.8,
                    threshold2_label=r"3$\sigma$ MeerKAT",
                    tmin=0.01,
                    tmax=10.0,
                    npoints=200,
                    output=output,
                )

        ska_line = axhline.call_args_list[0].kwargs
        self.assertEqual(ska_line["color"], "navy")
        self.assertEqual(ska_line["linestyle"], "-")
        self.assertEqual(ska_line["linewidth"], 2.5)
        self.assertEqual(ska_line["zorder"], 3)
        self.assertEqual(
            grid.call_args_list[-1],
            unittest.mock.call(
                True,
                color="0.82",
                linewidth=0.7,
                alpha=0.65,
                zorder=0,
            ),
        )

    def test_make_detectability_plot_marks_duration_at_tmax_as_lower_bound(self):
        artifact = build_model_fit_artifact(
            example_cfg(),
            np.array([[0.001, 0.0005, 10.0, 500.0, 13.0, 2e4]]),
            {},
        )

        def always_detectable(_cfg, _theta, coordinates):
            times, _freqs = coordinates
            return {
                "total": np.full_like(times, 1e-3),
                "forward": np.full_like(times, 1e-3),
                "reverse": np.zeros_like(times),
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            output = os.path.join(tmpdir, "plot.png")
            with patch(
                "grbfit.detectability.evaluate_model_components",
                side_effect=always_detectable,
            ), patch("matplotlib.axes.Axes.set_title") as set_title:
                result = make_detectability_plot(
                    artifact,
                    freq=0.8,
                    threshold1=7.11,
                    threshold1_label=r"3$\sigma$ SKA-Mid Band 1",
                    threshold2=25.8,
                    threshold2_label=r"3$\sigma$ MeerKAT",
                    tmin=0.01,
                    tmax=10.0,
                    npoints=200,
                    output=output,
                )

        title = set_title.call_args.args[0]
        self.assertIn(">10 days detectable with SKA-Mid Band 1", title)
        self.assertIn(">10 days detectable with MeerKAT", title)
        self.assertTrue(result["det1_lower_bound"])
        self.assertTrue(result["det2_lower_bound"])

    def test_make_detectability_plot_no_warn_suppresses_fixed_warning_text(self):
        artifact = build_model_fit_artifact(
            example_cfg(),
            np.array([[0.001, 0.0005, 10.0, 500.0, 13.0, 2e4]]),
            {},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output = os.path.join(tmpdir, "plot.png")
            with patch(
                "grbfit.detectability.fixed_parameter_warnings",
                return_value=[r"$F_0$ = 0.001 Jy"],
            ), patch("matplotlib.axes.Axes.text") as text:
                result = make_detectability_plot(
                    artifact,
                    freq=0.8,
                    threshold1=7.11,
                    threshold1_label=r"3$\sigma$ SKA-Mid Band 1",
                    threshold2=25.8,
                    threshold2_label=r"3$\sigma$ MeerKAT",
                    tmin=0.01,
                    tmax=10.0,
                    npoints=200,
                    output=output,
                    no_warn=True,
                )

        self.assertEqual(result["fixed_parameter_warnings"], [r"$F_0$ = 0.001 Jy"])
        text.assert_not_called()


if __name__ == "__main__":
    unittest.main()
