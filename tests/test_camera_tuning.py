"""
Pytest tests for camera tuning ISP pipeline modules.

Tests the ISP processing modules and pipeline from isp_pipeline_demo.py.
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isp_pipeline_demo import (
    ISPPipeline,
    ExposureModule,
    GammaModule,
    WhiteBalanceModule,
    DenoiseModule,
    SharpenModule,
    ContrastModule,
    SaturationModule,
    create_baseline_pipeline,
    create_adaptive_pipeline,
)


def make_test_image(h=64, w=64):
    """Create a synthetic test image in [0, 1] float range."""
    return np.random.rand(h, w, 3).astype(np.float32) * 0.8 + 0.1


class TestExposureModule:
    def test_zero_exposure_no_change(self):
        mod = ExposureModule(exposure_value=0.0)
        img = make_test_image()
        out = mod.process(img)
        np.testing.assert_allclose(out, img, atol=1e-6)

    def test_positive_exposure_brightens(self):
        mod = ExposureModule(exposure_value=1.0)
        img = make_test_image()
        out = mod.process(img)
        assert out.mean() >= img.mean()

    def test_output_clipped_to_01(self):
        mod = ExposureModule(exposure_value=3.0)
        img = make_test_image()
        out = mod.process(img)
        assert out.max() <= 1.0
        assert out.min() >= 0.0


class TestGammaModule:
    def test_gamma_one_no_change(self):
        mod = GammaModule(gamma=1.0)
        img = make_test_image()
        out = mod.process(img)
        np.testing.assert_allclose(out, np.clip(img, 0.001, 1.0), atol=1e-5)

    def test_gamma_less_than_one_brightens(self):
        mod = GammaModule(gamma=0.5)
        img = np.full((16, 16, 3), 0.25, dtype=np.float32)
        out = mod.process(img)
        assert out.mean() > 0.25


class TestWhiteBalanceModule:
    def test_default_gains_no_change(self):
        mod = WhiteBalanceModule()
        img = make_test_image()
        out = mod.process(img)
        np.testing.assert_allclose(out, img, atol=1e-6)

    def test_custom_gains(self):
        mod = WhiteBalanceModule(rgb_gains=[1.5, 1.0, 0.8])
        img = np.full((16, 16, 3), 0.5, dtype=np.float32)
        out = mod.process(img)
        assert out[0, 0, 0] > out[0, 0, 1]
        assert out[0, 0, 1] > out[0, 0, 2]

    def test_mutable_default_isolation(self):
        mod1 = WhiteBalanceModule()
        mod2 = WhiteBalanceModule()
        mod1.parameters['rgb_gains'][0] = 99.0
        assert mod2.parameters['rgb_gains'][0] != 99.0


class TestISPPipeline:
    def test_empty_pipeline_passthrough(self):
        pipeline = ISPPipeline()
        img = make_test_image()
        out = pipeline.process_image(img)
        np.testing.assert_array_equal(out, img)

    def test_add_and_process(self):
        pipeline = ISPPipeline()
        pipeline.add_module(ExposureModule(exposure_value=0.5))
        img = make_test_image()
        out = pipeline.process_image(img)
        assert out.shape == img.shape

    def test_disable_module(self):
        pipeline = ISPPipeline()
        pipeline.add_module(ExposureModule(exposure_value=2.0))
        pipeline.disable_module("ExposureAdjustment")
        img = make_test_image()
        out = pipeline.process_image(img)
        np.testing.assert_array_equal(out, img)

    def test_processing_times_recorded(self):
        pipeline = ISPPipeline()
        pipeline.add_module(GammaModule(gamma=0.8))
        pipeline.process_image(make_test_image())
        assert "Gamma Correction" in pipeline.processing_times


class TestFactoryFunctions:
    def test_create_baseline_pipeline(self):
        pipeline = create_baseline_pipeline()
        assert len(pipeline.modules) > 0
        out = pipeline.process_image(make_test_image())
        assert out.shape == (64, 64, 3)

    def test_create_adaptive_pipeline(self):
        pipeline = create_adaptive_pipeline()
        assert len(pipeline.modules) > 0
        out = pipeline.process_image(make_test_image())
        assert out.shape == (64, 64, 3)
