import unittest

import torch

from martinodes.LatentAVSlicer import LatentAVSlicer


def latent():
    video = torch.arange(12).reshape(1, 1, 12, 1, 1)
    audio = torch.arange(65).reshape(1, 1, 65)
    return {"samples": [video, audio]}


class LatentAVSlicerTests(unittest.TestCase):
    def test_start_relative_to_end_with_both_end_modes(self):
        for end_mode, end_seconds, expected_video, expected_audio in (
            ("end", 0, list(range(7, 12)), list(range(37, 65))),
            ("start", 39 / 24, list(range(7, 12)), list(range(37, 65))),
        ):
            with self.subTest(end_mode=end_mode):
                result, = LatentAVSlicer().run(
                    latent(), 17 / 24, end_seconds, start_offset_from="end",
                    end_offset_from=end_mode, video_fps=24,
                )
                video, audio = result["samples"]
                self.assertEqual(video.flatten().tolist(), expected_video)
                self.assertEqual(audio.flatten().tolist(), expected_audio)

    def test_start_from_end_clamps_to_beginning(self):
        result, = LatentAVSlicer().run(
            latent(), 100, 0, start_offset_from="end", end_offset_from="end", video_fps=24,
        )
        video, audio = result["samples"]
        self.assertEqual(video.flatten().tolist(), list(range(12)))
        self.assertEqual(audio.flatten().tolist(), list(range(65)))

    def test_both_offsets_from_end_trim_opposite_sides(self):
        result, = LatentAVSlicer().run(
            latent(), 34 / 24, 17 / 24, start_offset_from="end", end_offset_from="end", video_fps=24,
        )
        video, audio = result["samples"]
        self.assertEqual(video.flatten().tolist(), list(range(2, 7)))
        self.assertEqual(audio.flatten().tolist(), list(range(8, 37)))

    def test_start_from_end_at_end_raises_for_empty_slice(self):
        with self.assertRaisesRegex(ValueError, "empty latent"):
            LatentAVSlicer().run(latent(), 0, 0, start_offset_from="end", end_offset_from="end", video_fps=24)

    def test_default_start_is_relative_to_beginning(self):
        result, = LatentAVSlicer().run(latent(), 17 / 24, 0, end_offset_from="end")
        video, audio = result["samples"]
        self.assertEqual(video.flatten().tolist(), list(range(5, 12)))
        self.assertEqual(audio.flatten().tolist(), list(range(28, 65)))

    def test_legacy_offset_keywords_are_rejected(self):
        for keyword in ("start_offset", "end_offset"):
            with self.subTest(keyword=keyword), self.assertRaises(TypeError):
                LatentAVSlicer().run(latent(), **{keyword: 1})

    def test_full_block_alignment_trims_end_and_preserves_start(self):
        for start_mode, start_seconds, expected_video, expected_audio in (
            ("start", 17 / 24, list(range(5, 12)), list(range(28, 65))),
            ("end", 17 / 24, list(range(7, 9)), list(range(37, 45))),
        ):
            with self.subTest(start_mode=start_mode):
                result, = LatentAVSlicer().run(
                    latent(), start_seconds, 0, start_offset_from=start_mode,
                    end_offset_from="end", align_full_block=True,
                )
                video, audio = result["samples"]
                self.assertEqual(video.flatten().tolist(), expected_video)
                self.assertEqual(audio.flatten().tolist(), expected_audio)

    def test_full_block_alignment_fits_available_audio(self):
        source = latent()
        source["samples"][1] = source["samples"][1][:, :, :40]
        result, = LatentAVSlicer().run(source, end_offset_from="end", align_full_block=True)
        video, audio = result["samples"]
        self.assertEqual(video.flatten().tolist(), list(range(7)))
        self.assertEqual(audio.flatten().tolist(), list(range(37)))

    def test_full_block_alignment_with_absolute_end_and_another_frame_rate(self):
        source = latent()
        source["samples"][0] = torch.arange(20).reshape(1, 1, 20, 1, 1)
        source["samples"][1] = torch.arange(80).reshape(1, 1, 80)
        result, = LatentAVSlicer().run(
            source, 34 / 30, 39 / 30, start_offset_from="end",
            end_offset_from="start", video_fps=30, align_full_block=True,
        )
        video, audio = result["samples"]
        self.assertEqual(video.flatten().tolist(), list(range(10, 12)))
        self.assertEqual(audio.flatten().tolist(), list(range(35, 42)))

    def test_full_block_alignment_defaults_to_disabled(self):
        default, = LatentAVSlicer().run(
            latent(), 17 / 24, 0, start_offset_from="end", end_offset_from="end",
        )
        disabled, = LatentAVSlicer().run(
            latent(), 17 / 24, 0, start_offset_from="end", end_offset_from="end",
            align_full_block=False,
        )
        for actual, expected in zip(default["samples"], disabled["samples"]):
            torch.testing.assert_close(actual, expected)
        self.assertEqual(default["samples"][0].flatten().tolist(), list(range(7, 12)))

    def test_full_block_alignment_rejects_range_shorter_than_tail(self):
        source = latent()
        source["samples"][0] = source["samples"][0][:, :, :1]
        with self.assertRaisesRegex(ValueError, "full.*block"):
            LatentAVSlicer().run(source, end_offset_from="end", align_full_block=True)

    def test_full_block_alignment_rejects_insufficient_audio(self):
        source = latent()
        source["samples"][1] = source["samples"][1][:, :, :7]
        with self.assertRaisesRegex(ValueError, "full.*block"):
            LatentAVSlicer().run(source, end_offset_from="end", align_full_block=True)


if __name__ == "__main__":
    unittest.main()
