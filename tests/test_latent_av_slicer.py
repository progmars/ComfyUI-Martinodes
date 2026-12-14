import unittest

import torch

from martinodes.LatentAVSlicer import LatentAVSlicer


def latent(video_tokens=12, audio_tokens=65):
    video = torch.arange(video_tokens).reshape(1, 1, video_tokens, 1, 1)
    audio = torch.arange(audio_tokens).reshape(1, 1, audio_tokens)
    return {"samples": [video, audio]}


class LatentAVSlicerTests(unittest.TestCase):
    def test_one_second_tail_keeps_full_block_despite_audio_rounding(self):
        source = latent(107, 603)
        for end_mode, end_seconds in (("end", 0.0), ("start", 362 / 24)):
            with self.subTest(end_mode=end_mode):
                result, = LatentAVSlicer().run(
                    source, 1.0, end_seconds, start_offset_from="end",
                    end_offset_from=end_mode, video_fps=24, align_full_block=True,
                )
                video, audio = result["samples"]
                self.assertEqual(video.flatten().tolist(), list(range(100, 107)))
                self.assertEqual(audio.flatten().tolist(), list(range(567, 603)))

    def test_tail_still_trims_when_audio_is_actually_missing(self):
        result, = LatentAVSlicer().run(
            latent(107, 602), 1.0, 0.0, start_offset_from="end",
            end_offset_from="end", video_fps=24, align_full_block=True,
        )
        video, audio = result["samples"]
        self.assertEqual(video.flatten().tolist(), list(range(100, 102)))
        self.assertEqual(audio.flatten().tolist(), list(range(567, 575)))

    def test_exact_frame_boundaries_do_not_lose_a_fragment(self):
        for fps, start_frames, full_block, fragments in (
            (24, 34, False, 2), (24, 34, True, 1),
            (30, 17, False, 1), (30, 17, True, 3),
            (29.97, 17, False, 1), (29.97, 17, True, 3),
        ):
            with self.subTest(fps=fps, full_block=full_block):
                frames = fragments * 17 + (5 if full_block else 0)
                result, = LatentAVSlicer().run(
                    latent(32, 300), start_frames / fps, (start_frames + frames) / fps,
                    end_offset_from="start", video_fps=fps, align_full_block=full_block,
                )
                video, audio = result["samples"]
                start_token = start_frames // 17 * 5
                video_tokens = fragments * 5 + (2 if full_block else 0)
                self.assertEqual(video.flatten().tolist(), list(range(start_token, start_token + video_tokens)))
                self.assertEqual(audio.shape[-1], round((start_frames + frames) * 40 / fps) - round(start_frames * 40 / fps))

    def test_duration_just_below_boundary_rounds_down(self):
        for full_block, frames, tokens in ((False, 34, 5), (True, 39, 7)):
            with self.subTest(full_block=full_block):
                result, = LatentAVSlicer().run(
                    latent(), end_offset_seconds=(frames - 1e-6) / 24,
                    end_offset_from="start", align_full_block=full_block,
                )
                self.assertEqual(result["samples"][0].shape[2], tokens)

    def test_one_second_maximizes_duration_for_each_alignment_mode(self):
        for full_block, video_tokens, audio_tokens in ((False, 5, 28), (True, 7, 37)):
            with self.subTest(full_block=full_block):
                result, = LatentAVSlicer().run(
                    latent(), end_offset_seconds=1.0, end_offset_from="start",
                    video_fps=24, align_full_block=full_block,
                )
                video, audio = result["samples"]
                self.assertEqual(video.flatten().tolist(), list(range(video_tokens)))
                self.assertEqual(audio.flatten().tolist(), list(range(audio_tokens)))

    def test_duration_is_calculated_from_aligned_start_without_rounding_up(self):
        source = {"samples": [
            torch.arange(22).reshape(1, 1, 22, 1, 1),
            torch.arange(122).reshape(1, 1, 122),
        ]}
        for full_block, video_tokens, audio_end in ((False, 5, 57), (True, 7, 65)):
            for end_mode, end_seconds in (("start", 50 / 24), ("end", 23 / 24)):
                with self.subTest(full_block=full_block, end_mode=end_mode):
                    result, = LatentAVSlicer().run(
                        source, 17 / 24, end_seconds, end_offset_from=end_mode,
                        align_full_block=full_block,
                    )
                    video, audio = result["samples"]
                    self.assertEqual(video.flatten().tolist(), list(range(5, 5 + video_tokens)))
                    self.assertEqual(audio.flatten().tolist(), list(range(28, audio_end)))

    def test_start_relative_to_end_with_both_end_modes(self):
        for end_mode, end_seconds, expected_video, expected_audio in (
            ("end", 0, list(range(5, 10)), list(range(28, 57))),
            ("start", 39 / 24, list(range(5, 10)), list(range(28, 57))),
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
        self.assertEqual(video.flatten().tolist(), list(range(10)))
        self.assertEqual(audio.flatten().tolist(), list(range(57)))

    def test_both_offsets_from_end_trim_opposite_sides(self):
        result, = LatentAVSlicer().run(
            latent(), 34 / 24, 17 / 24, start_offset_from="end", end_offset_from="end", video_fps=24,
        )
        video, audio = result["samples"]
        self.assertEqual(video.flatten().tolist(), list(range(5)))
        self.assertEqual(audio.flatten().tolist(), list(range(28)))

    def test_start_from_end_at_end_raises_for_empty_slice(self):
        with self.assertRaisesRegex(ValueError, "empty latent"):
            LatentAVSlicer().run(latent(), 0, 0, start_offset_from="end", end_offset_from="end", video_fps=24)

    def test_default_start_is_relative_to_beginning(self):
        result, = LatentAVSlicer().run(latent(), 17 / 24, 0, end_offset_from="end")
        video, audio = result["samples"]
        self.assertEqual(video.flatten().tolist(), list(range(5, 10)))
        self.assertEqual(audio.flatten().tolist(), list(range(28, 57)))

    def test_legacy_offset_keywords_are_rejected(self):
        for keyword in ("start_offset", "end_offset"):
            with self.subTest(keyword=keyword), self.assertRaises(TypeError):
                LatentAVSlicer().run(latent(), **{keyword: 1})

    def test_full_block_alignment_trims_end_and_preserves_start(self):
        for start_mode, start_seconds, expected_video, expected_audio in (
            ("start", 17 / 24, list(range(5, 12)), list(range(28, 65))),
            ("end", 17 / 24, list(range(5, 12)), list(range(28, 65))),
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
        self.assertEqual(audio.flatten().tolist(), list(range(45, 52)))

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
        self.assertEqual(default["samples"][0].flatten().tolist(), list(range(5, 10)))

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
