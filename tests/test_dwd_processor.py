import collections
import hashlib
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
import comfy.nested_tensor
import folder_paths

from martinodes.DWDProcessor import DWDProcessor, find_dwd_namespace
from martinodes.LatentAVLoadSave import LoadAVLatent, SaveAVLatent
from martinodes.LatentOverlappingConcatenator import concat_av_latents
from martinodes.shared import MINIMAX_H3_PARAMS


def fingerprint(video):
    return hashlib.sha1(video.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


class DWDProcessorTests(unittest.TestCase):
    def setUp(self):
        self.registry = collections.OrderedDict()
        self.dwd = {
            "DWD_PIXELS": self.registry,
            "MAX_DWD_PIXELS": 2,
            "latent_fingerprint": fingerprint,
            "get_dwd_pixels": self.get_pixels,
        }
        self.processor = DWDProcessor()
        self.video = torch.arange(2).reshape(1, 1, 2, 1, 1).float()
        self.audio = torch.zeros(1, 1, 8)
        self.latent = {
            "samples": comfy.nested_tensor.NestedTensor([self.video, self.audio]),
            "tag": "original",
        }
        self.pixels = torch.linspace(-1, 1, 5).reshape(5, 1, 1, 1)

    def get_pixels(self, latent):
        samples = latent["samples"]
        video = samples.unbind()[0] if samples.is_nested else samples
        pixels = self.registry.get(fingerprint(video))
        if pixels is None:
            raise RuntimeError("No DWD pixels for this latent")
        return pixels.float()

    def test_registry_pixels_are_attached_without_mutating_input(self):
        self.registry[fingerprint(self.video)] = self.pixels
        with patch("martinodes.DWDProcessor.find_dwd_namespace", return_value=self.dwd):
            result, = self.processor.run(self.latent)
        self.assertNotIn("dwd_pixels", self.latent)
        self.assertEqual(result["tag"], "original")
        self.assertEqual(result["dwd_pixels"].dtype, torch.float16)
        self.assertTrue(torch.equal(result["dwd_pixels"].float(), self.pixels))

    def test_discovers_loaded_dwd_module(self):
        module = types.ModuleType("test_piflow_dwd")
        module.__dict__.update(self.dwd)
        with patch.dict(sys.modules, {"test_piflow_dwd": module}):
            self.assertIs(find_dwd_namespace(), module.__dict__)
            self.registry[fingerprint(self.video)] = self.pixels
            result, = self.processor.run(self.latent)
        self.assertTrue(torch.equal(result["dwd_pixels"].float(), self.pixels))

    def test_embedded_pixels_replace_registry_entry_for_video_and_joint_latents(self):
        for samples in (self.video, self.latent["samples"]):
            with self.subTest(nested=samples is not self.video):
                self.registry.clear()
                self.registry["old"] = self.pixels
                self.registry["older"] = self.pixels
                latent = {"samples": samples, "dwd_pixels": self.pixels.half()}
                with patch("martinodes.DWDProcessor.find_dwd_namespace", return_value=self.dwd):
                    result, = self.processor.run(latent)
                self.assertIs(result, latent)
                self.assertNotIn("old", self.registry)
                self.assertTrue(torch.equal(self.get_pixels(latent), self.pixels))
                self.registry[fingerprint(self.video)] = torch.zeros_like(self.pixels)
                with patch("martinodes.DWDProcessor.find_dwd_namespace", return_value=self.dwd):
                    self.processor.run(latent)
                self.assertTrue(torch.equal(self.get_pixels(latent), self.pixels))

    def test_missing_registry_or_pixels_pass_through_and_other_errors_propagate(self):
        with patch("martinodes.DWDProcessor.find_dwd_namespace", return_value=None):
            self.assertIs(self.processor.run(self.latent)[0], self.latent)
        with patch("martinodes.DWDProcessor.find_dwd_namespace", return_value=self.dwd):
            self.assertIs(self.processor.run(self.latent)[0], self.latent)
            self.dwd["get_dwd_pixels"] = lambda _: (_ for _ in ()).throw(RuntimeError("unexpected"))
            with self.assertRaisesRegex(RuntimeError, "unexpected"):
                self.processor.run(self.latent)

    def test_save_load_bridge_and_concatenation_without_registry_access(self):
        self.registry[fingerprint(self.video)] = self.pixels
        with patch("martinodes.DWDProcessor.find_dwd_namespace", return_value=self.dwd):
            attached, = self.processor.run(self.latent)
        with tempfile.TemporaryDirectory() as output:
            with patch.object(folder_paths, "get_output_directory", return_value=output), \
                 patch.object(folder_paths, "get_save_image_path", return_value=(output, "test", 1, "", "")):
                SaveAVLatent().save(self.latent, "test", "")
                without_pixels, = LoadAVLatent().load("test_00001.avlatent", None)
                self.assertNotIn("dwd_pixels", without_pixels)

                SaveAVLatent().save(attached, "test", "")
                self.registry.clear()
                loaded, = LoadAVLatent().load("", os.path.join(output, "test_00001.avlatent"))
                self.assertFalse(self.registry)
                self.assertEqual(loaded["dwd_pixels"].dtype, torch.float16)
                self.assertTrue(torch.allclose(loaded["dwd_pixels"].float(), self.pixels, atol=1 / 127))

        with patch("martinodes.DWDProcessor.find_dwd_namespace", return_value=None):
            combined = concat_av_latents(
                24, 0, "av_latent_1", "av_latent_1", MINIMAX_H3_PARAMS,
                loaded, loaded, audio_overlap_tokens=0,
            )
        self.assertEqual(combined["dwd_pixels"].shape[0], 5)
        self.assertFalse(self.registry)
        with patch("martinodes.DWDProcessor.find_dwd_namespace", return_value=self.dwd):
            self.processor.run(combined)
        self.assertTrue(torch.equal(self.get_pixels(combined), combined["dwd_pixels"].float()))

    def test_concatenation_rejects_one_sided_pixels_without_piflow(self):
        with self.assertRaisesRegex(RuntimeError, "Only one input"):
            concat_av_latents(
                24, 0, "av_latent_1", "av_latent_1", MINIMAX_H3_PARAMS,
                {**self.latent, "dwd_pixels": self.pixels}, self.latent,
                audio_overlap_tokens=0,
            )


if __name__ == "__main__":
    unittest.main()
