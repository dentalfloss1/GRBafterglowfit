import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

from grbfit.data import load_swift_data


XRT_ROW = "86400 1 -1 1e-12 2e-13 -2e-13\n"


class LoadSwiftDataTests(unittest.TestCase):
    def _load(self, section):
        with TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "xrt.txt"
            filepath.write_text(f"READ TERR 1 2\n! {section}\n{XRT_ROW}")
            return load_swift_data(filepath, 1.71, 1.0)

    def test_loads_pc_section(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            data = self._load("PC")

        self.assertEqual(caught, [])
        self.assertEqual(len(data), 1)
        self.assertEqual(data.iloc[0]["instrument"], "XRT")

    def test_warns_when_loading_pc_incbad_section(self):
        with self.assertWarnsRegex(
            UserWarning,
            "You are including XRT data marked as bad",
        ):
            data = self._load("PC_incbad")

        self.assertEqual(len(data), 1)


if __name__ == "__main__":
    unittest.main()


class CommentedDataRowTests(unittest.TestCase):
    """A '!' data row inside the PC block is a comment, not a section header.

    Treating it as a header silently dropped that row and every row after it,
    which is the natural way to try to excise an X-ray flare.
    """

    def _write(self, directory, text):
        path = Path(directory) / "xrt.txt"
        path.write_text(text)
        return str(path)

    BODY = (
        "READ TERR 1 2\n"
        "! PC\n"
        "100.0\t10.0\t-10.0\t1.0e-11\t1.0e-12\t-1.0e-12\n"
        "200.0\t10.0\t-10.0\t9.0e-12\t1.0e-12\t-1.0e-12\n"
        "300.0\t10.0\t-10.0\t8.0e-12\t1.0e-12\t-1.0e-12\n"
        "400.0\t10.0\t-10.0\t7.0e-12\t1.0e-12\t-1.0e-12\n"
    )

    def test_commented_row_is_skipped_and_later_rows_survive(self):
        with TemporaryDirectory() as tmp:
            commented = self.BODY.replace("200.0\t", "! 200.0\t")
            frame = load_swift_data(self._write(tmp, commented), 2.0, 1.0)
        seconds = sorted(round(v * 86400) for v in frame["obsdate"])
        self.assertEqual(seconds, [100, 300, 400])

    def test_uncommented_file_is_unchanged(self):
        with TemporaryDirectory() as tmp:
            frame = load_swift_data(self._write(tmp, self.BODY), 2.0, 1.0)
        self.assertEqual(len(frame), 4)

    def test_following_section_header_still_ends_the_block(self):
        with TemporaryDirectory() as tmp:
            text = self.BODY + "! PC_incbad\n999.0\t1.0\t-1.0\t1e-13\t1e-14\t-1e-14\n"
            frame = load_swift_data(self._write(tmp, text), 2.0, 1.0)
        seconds = sorted(round(v * 86400) for v in frame["obsdate"])
        self.assertEqual(seconds, [100, 200, 300, 400])
