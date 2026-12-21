import io
import unittest
import zipfile


import numpy as np
from PIL import Image

import fabricsight

from fabric.directional import coherent


class WorkbenchTests(unittest.TestCase):
    def test_no_peak(self):
        t = np.ones((128, 192), dtype=np.float32)
        self.assertFalse(coherent(t, [], t, repeat=True).any())

    def test_synthetic_cases_and_roi(self):
        client = fabricsight.app.test_client()
        entries = {s["id"] for s in client.get("/catalog").get_json()}
        self.assertTrue({"felt", "same", "grid"} <= entries)
        for method in ("baseline", "local", "full", "direction", "repeat"):
            res = client.post("/analyze", data=dict(key="same", method=method, roi="0,0,192,192"))
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["stats"]["width"], 192)
            self.assertIn("reference", res.json["images"])
        self.assertEqual(client.post("/analyze", data=dict(key="same", roi="-1,0,192,192")).status_code, 400)

    def test_upload_export(self):
        client = fabricsight.app.test_client()
        photo = io.BytesIO()
        Image.new("RGB", (192, 192), "gray").save(photo, "PNG")
        photo.seek(0)
        res = client.post("/analyze", data={"photo": (photo, "test.png"), "zip": "1"})
        with zipfile.ZipFile(io.BytesIO(res.data)) as z:
            self.assertIn("metrics.csv", z.namelist())
            self.assertIn("result.png", z.namelist())
