import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image

import app as webapp


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.client = webapp.app.test_client()

    def _upload(self):
        buf = io.BytesIO()
        Image.new("RGB", (128, 128), "gray").save(buf, "PNG")
        buf.seek(0)
        res = self.client.post(
            "/api/upload",
            data={"file": (buf, "test.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        return res.get_json()["source"]

    def test_methods_endpoint_lists_latest(self):
        ids = {m["id"] for m in self.client.get("/api/methods").get_json()["methods"]}
        self.assertTrue({"baseline", "local", "full", "direction", "repeat"} <= ids)

    def test_process_latest_methods(self):
        source = self._upload()
        for method in ("repeat", "direction", "full"):
            res = self.client.post(
                "/api/process",
                json={"source": source, "method": method, "strength": 0.9, "beta": 0.85},
            )
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertTrue(data["ok"])
            self.assertEqual(data["stats"]["method"], method)
            self.assertEqual(data["method_label"], webapp.METHOD_LABELS[method])
            if method in {"repeat", "direction"}:
                self.assertAlmostEqual(data["stats"]["directional_beta"], 0.85, places=2)

    def test_default_method_is_repeat(self):
        source = self._upload()
        res = self.client.post("/api/process", json={"source": source})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["stats"]["method"], "repeat")


if __name__ == "__main__":
    unittest.main()
