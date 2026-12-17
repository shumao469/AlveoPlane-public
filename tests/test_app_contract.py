import ast
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AppContracts(unittest.TestCase):
    def test_web_parses(self):
        ast.parse((ROOT / "web/app.py").read_text(encoding="utf-8-sig"))

    def test_desktop_is_x64(self):
        data = (ROOT / "desktop/AlveoPlane.exe").read_bytes()
        self.assertEqual(data[:2], b"MZ")
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        self.assertEqual(data[pe:pe + 4], b"PE\0\0")
        self.assertEqual(struct.unpack_from("<H", data, pe + 4)[0], 0x8664)


if __name__ == "__main__":
    unittest.main()
