import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fabric.haar import haar_dwt2, upsample_to
from fabric.processing import ProcessParams, process_image
from fabric.spectrum import band_energy, detect_periodic_peaks, notch_filter
from fabric.synthetic import make_case


class HaarTests(unittest.TestCase):
    def test_shapes_and_upsample(self):
        img = np.random.default_rng(0).random((65, 63)).astype(np.float32)
        approx, details = haar_dwt2(img, levels=3)
        self.assertEqual(len(details), 3)
        for lh, hl, hh in details:
            self.assertEqual(lh.shape, hl.shape)
            self.assertEqual(lh.shape, hh.shape)
        up = upsample_to(details[0][0], img.shape)
        self.assertEqual(up.shape, img.shape)


class SpectrumTests(unittest.TestCase):
    def test_detect_period_of_grating(self):
        size = 256
        y, x = np.mgrid[0:size, 0:size].astype(np.float32)
        phase = 2 * np.pi * (x * np.cos(0.4) + y * np.sin(0.4)) / 16.0
        img = 0.5 + 0.12 * np.sin(phase)
        peaks = detect_periodic_peaks(img, max_peaks=6, prominence=2.0)
        self.assertTrue(peaks)
        periods = [p["period"] for p in peaks]
        self.assertTrue(any(abs(p - 16.0) < 1.8 for p in periods), periods)

    def test_notch_reduces_band_energy(self):
        size = 256
        y, x = np.mgrid[0:size, 0:size].astype(np.float32)
        phase = 2 * np.pi * (x * np.cos(0.3) + y * np.sin(0.3)) / 12.0
        img = 0.5 + 0.10 * np.sin(phase)
        peaks = detect_periodic_peaks(img, max_peaks=4, prominence=2.0)
        filtered, _ = notch_filter(img, peaks, sigma_px=2.5)
        e0 = band_energy(img, peaks, 2.5, size)
        e1 = band_energy(filtered, peaks, 2.5, size)
        self.assertLess(e1, e0 * 0.5)


class PipelineTests(unittest.TestCase):
    def test_baseline_and_full_shapes(self):
        case = make_case(123, size=192)
        for method in ("baseline", "local", "full"):
            res = process_image(
                case.composite,
                ProcessParams(method=method, strength=0.8, win_size=96),
                analysis=True,
            )
            self.assertEqual(res.rgb.shape, case.composite.shape)
            self.assertEqual(res.texture.shape, case.composite.shape[:2])
            self.assertTrue(np.all(res.rgb >= 0.0))
            self.assertTrue(np.all(res.rgb <= 1.0))
            self.assertIn("peak_count", res.stats)
            self.assertEqual(len(res.wavelet_levels), 4)

    def test_local_confidence_range(self):
        case = make_case(321, size=192)
        res = process_image(
            case.composite,
            ProcessParams(method="local", strength=0.8, win_size=96),
            analysis=False,
        )
        self.assertGreaterEqual(float(res.confidence.min()), 0.0)
        self.assertLessEqual(float(res.confidence.max()), 1.0)
        self.assertGreaterEqual(float(res.protection.min()), 0.0)
        self.assertLessEqual(float(res.protection.max()), 1.0)


class SyntheticTests(unittest.TestCase):
    def test_masks_and_ground_truth(self):
        case = make_case(7, size=192)
        self.assertEqual(case.composite.shape, (192, 192, 3))
        self.assertTrue(case.target_mask.any())
        self.assertTrue(case.background_mask.any())
        self.assertFalse(np.any(case.target_mask & case.background_mask))
        self.assertIn("period1", case.meta)


if __name__ == "__main__":
    unittest.main()
