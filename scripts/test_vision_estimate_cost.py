#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType


SCRIPT_PATH = (
	Path(__file__).resolve().parent.parent
	/ "skills"
	/ "huggingface-vision-trainer"
	/ "scripts"
	/ "estimate_cost.py"
)


def load_estimator() -> ModuleType:
	spec = importlib.util.spec_from_file_location("vision_estimate_cost", SCRIPT_PATH)
	if spec is None or spec.loader is None:
		raise RuntimeError(f"could not load {SCRIPT_PATH}")
	module = importlib.util.module_from_spec(spec)
	sys.modules[spec.name] = module
	spec.loader.exec_module(module)
	return module


estimator = load_estimator()


class ExtractModelParamsTest(unittest.TestCase):
	def test_documented_vit_example_is_recognized(self) -> None:
		# The usage example in estimate_cost.py's docstring.
		self.assertEqual(estimator.extract_model_params("google/vit-base-patch16-224-in21k"), 86.6)

	def test_hyphen_and_underscore_spellings_match(self) -> None:
		cases = {
			"google/vit-base-patch16-224": 86.6,
			"timm/vit_base_patch16_224.augreg_in21k": 86.6,
			"timm/mobilenetv3-small-100": 2.5,
			"timm/mobilenetv3_small_100.lamb_in1k": 2.5,
			"apple/mobilevit-small": 5.6,
			"ustc-community/dfine-small-coco": 10.4,
			"PekingU/rtdetr-v2-r50vd": 43.0,
			"PekingU/rtdetr_v2_r50vd": 43.0,
			"facebook/sam-vit-base": 93.7,
		}
		for model_name, expected in cases.items():
			with self.subTest(model_name=model_name):
				self.assertEqual(estimator.extract_model_params(model_name), expected)

	def test_unknown_model_falls_back_to_default(self) -> None:
		self.assertEqual(estimator.extract_model_params("someone/unknown-model"), 30.0)


if __name__ == "__main__":
	unittest.main()
