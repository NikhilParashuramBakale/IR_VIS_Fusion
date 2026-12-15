"""Offline smoke tests for the published research workflow."""
import importlib
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from evaluation.common import ROOT, read_json
from evaluation.detection_metrics import match, validate
from evaluation.evaluate_fusion import Reference, evaluate_image
from scripts.fuse import FEATURE, fuse

class SmokeTests(unittest.TestCase):
    def test_selected_feature_implementations(self):
        selected = {
            "sift": ("sift_fusion_fast", "SIFTFeatureFusionFast"),
            "deep": ("deep_feature_fusion_fast", "DeepFeatureFusionFast"),
        }
        for method, (module_name, class_name) in selected.items():
            with self.subTest(method=method):
                self.assertEqual(FEATURE[method], (module_name, class_name))
                module = importlib.import_module(f"feature_level.{module_name}")
                self.assertTrue(hasattr(module, class_name))

    def test_frozen_image_ids(self):
        manifest = read_json(ROOT / "datasets/manifests/benchmark.json")
        self.assertEqual([len(x) for x in manifest.values()], [50,100,48,51])
        for records in manifest.values():
            self.assertEqual(len(records),len({row["id"] for row in records}))
            self.assertTrue(all(len(row["paths"]) == 13 for row in records))

    def test_grayscale_fusion(self):
        rng=np.random.default_rng(23)
        (ROOT/"runs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"runs") as temp:
            v,i=Path(temp)/"vis.png",Path(temp)/"ir.png"
            cv2.imwrite(str(v),rng.integers(0,256,(96,96,3),dtype=np.uint8))
            cv2.imwrite(str(i),rng.integers(0,256,(96,96),dtype=np.uint8))
            for method in ("laplacian","dwt","dtcwt","gff","edge_lap","atsm_gf"):
                with self.subTest(method=method):
                    result=fuse(method,v,i,cpu=True)
                    self.assertEqual(result.shape,(96,96))
                    self.assertEqual(result.dtype,np.uint8)

    def test_image_metrics(self):
        sample=np.arange(128**2,dtype=np.uint8).reshape(128,128)
        ref=Reference(sample)
        metrics=evaluate_image(ref,ref,ref)
        self.assertAlmostEqual(metrics["SSIM_AVG"],1)
        self.assertAlmostEqual(metrics["HIST_INTERSECTION"],1)

    def test_detection_metrics(self):
        validate()
        target={"class_id":0,"xyxy":[1,1,10,10]}
        boxes=[{**target,"confidence":.24},{**target,"confidence":.26}]
        tp,fp,fn=match([target],boxes,[0])
        self.assertEqual(tuple(map(len,(tp,fp,fn))),(1,0,0))

if __name__=="__main__":
    (ROOT/"runs").mkdir(exist_ok=True)
    unittest.main()
