import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from grbfit.data import load_data


class LoadDataTests(unittest.TestCase):
    def test_missing_optional_other_file_warns_and_continues(self):
        with TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            radio_file = tmpdir / "grbmeas.csv"
            pd.DataFrame(
                {
                    "obsdate": [1.0],
                    "freq": [10.0],
                    "flux": [100.0],
                    "err": [10.0],
                    "rms": [5.0],
                }
            ).to_csv(radio_file, index=False)

            missing_file = tmpdir / "otherdata.txt"
            cfg = {
                "data": {
                    "radio_file": str(radio_file),
                    "other_file": str(missing_file),
                }
            }

            with patch("builtins.print") as mock_print:
                data = load_data(cfg)

            mock_print.assert_called_once_with(
                f"⚠️ Warning: {missing_file} not found, skipping"
            )
            self.assertEqual(len(data), 1)
            self.assertEqual(data.iloc[0]["instrument"], "radio")


if __name__ == "__main__":
    unittest.main()
