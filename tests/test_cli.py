import contextlib
import io
import os
import tempfile
import unittest

from grbfit.run import apply_quick_mode, main, parse_args


class CliTests(unittest.TestCase):
    def test_help_exits_without_creating_config(self):
        with tempfile.TemporaryDirectory() as directory:
            old_directory = os.getcwd()
            try:
                os.chdir(directory)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    with self.assertRaises(SystemExit) as raised:
                        main(["--help"])
                self.assertEqual(raised.exception.code, 0)
                self.assertIn("--quick", output.getvalue())
                self.assertFalse(os.path.exists("config.yaml"))
            finally:
                os.chdir(old_directory)

    def test_quick_mode_changes_sampler_settings_in_memory(self):
        self.assertTrue(parse_args(["--quick"]).quick)
        config = {"fit": {"mcmc_mode": "adaptive", "burn_in": 1000, "nsteps": 2000}}
        apply_quick_mode(config)
        self.assertEqual(config["fit"], {
            "mcmc_mode": "fixed", "burn_in": 100, "nsteps": 300
        })


if __name__ == "__main__":
    unittest.main()
