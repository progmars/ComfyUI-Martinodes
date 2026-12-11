import unittest

import torch
from comfy.nested_tensor import NestedTensor

from martinodes.LatentAVMaskedExtender import LatentAVMaskedExtender
from martinodes.LatentOverlappingConcatenator import (
    LatentListOverlappingConcatenator,
    LatentOverlappingConcatenator,
)


def latent(video_tokens=12, audio_tokens=65, offset=0):
    video = (torch.arange(video_tokens, dtype=torch.float32) + offset).reshape(1, 1, -1, 1, 1)
    audio = (torch.arange(audio_tokens, dtype=torch.float32) + offset).reshape(1, 1, -1)
    return {"samples": NestedTensor([video, audio])}


class TailAlignmentTests(unittest.TestCase):
    def test_extender_tail_keeps_start_and_trims_suffix(self):
        for mode in ("extend_tail", "prepend_tail"):
            with self.subTest(mode=mode):
                result, injected = LatentAVMaskedExtender().run(
                    latent(offset=100), mode, 22 / 24, 24, 0, 0, False, 0,
                    extendable_latent=latent(),
                )
                video, audio = result["samples"].unbind()
                injected_video, injected_audio = injected["samples"].unbind()
                video_mask, audio_mask = result["noise_mask"].unbind()
                if mode == "extend_tail":
                    expected_video = list(range(5, 10)) + list(range(105, 112))
                    expected_audio = list(range(28, 56)) + list(range(128, 165))
                else:
                    expected_video = list(range(100, 107)) + list(range(5, 10))
                    expected_audio = list(range(100, 137)) + list(range(28, 56))
                self.assertEqual(video.flatten().tolist(), expected_video)
                self.assertEqual(audio.flatten().tolist(), expected_audio)
                self.assertEqual(injected_video.flatten().tolist(), list(range(5, 10)))
                self.assertEqual(injected_audio.flatten().tolist(), list(range(28, 56)))
                self.assertEqual((video_mask == 0).sum().item(), 5)
                self.assertEqual((audio_mask == 0).sum().item(), 28)

    def test_extender_head_is_unchanged(self):
        result, injected = LatentAVMaskedExtender().run(
            latent(offset=100), "extend_head", 22 / 24, 24, 0, 0, False, 0,
            extendable_latent=latent(),
        )
        video, audio = result["samples"].unbind()
        injected_video, injected_audio = injected["samples"].unbind()
        self.assertEqual(video.flatten().tolist(), list(range(7)) + list(range(107, 112)))
        self.assertEqual(audio.flatten().tolist(), list(range(37)) + list(range(137, 165)))
        self.assertEqual(injected_video.flatten().tolist(), list(range(7)))
        self.assertEqual(injected_audio.flatten().tolist(), list(range(37)))

    def test_extender_without_source_returns_empty_injected_latent(self):
        _, injected = LatentAVMaskedExtender().run(
            latent(), "extend_tail", 1, 24, 0, 0, False, 0,
        )
        video, audio = injected["samples"].unbind()
        self.assertEqual(video.shape[2], 0)
        self.assertEqual(audio.shape[-1], 0)

    def test_pairwise_concatenator_trims_before_resolving_overlap(self):
        for resolve in ("av_latent_1", "av_latent_2", "crossfade"):
            with self.subTest(resolve=resolve):
                source = latent()
                result, = LatentOverlappingConcatenator().run(
                    24, 22 / 24, resolve, resolve, source, latent(offset=100),
                )
                video, audio = result["samples"].unbind()
                self.assertEqual(video.shape[2], 17)
                self.assertEqual(audio.shape[-1], 93)
                torch.testing.assert_close(video[:, :, :5], source["samples"].unbind()[0][:, :, :5])
                self.assertEqual(video.flatten()[-7:].tolist(), list(range(105, 112)))
                self.assertEqual(audio.flatten()[-37:].tolist(), list(range(128, 165)))
                if resolve == "av_latent_1":
                    self.assertEqual(video.flatten()[:10].tolist(), list(range(10)))
                    self.assertEqual(audio.flatten()[:56].tolist(), list(range(56)))
                self.assertEqual(source["samples"].unbind()[0].shape[2], 12)

    def test_list_concatenator_preserves_drift_compensation(self):
        result, = LatentListOverlappingConcatenator().run(
            [latent(), latent(offset=100), latent(offset=200)],
            [24], [22 / 24], ["previous"], ["previous"],
        )
        video, audio = result["samples"].unbind()
        self.assertEqual(video.flatten().tolist(), list(range(10)) + list(range(105, 110)) + list(range(205, 212)))
        self.assertEqual(audio.shape[-1], round(73 * 40 / 24))
        self.assertEqual(audio.flatten()[-37:].tolist(), list(range(228, 265)))

    def test_minimum_tail_does_not_select_entire_source(self):
        result, _ = LatentAVMaskedExtender().run(
            latent(offset=100), "extend_tail", 5 / 24, 24, 0, 0, False, 0,
            extendable_latent=latent(),
        )
        video, audio = result["samples"].unbind()
        self.assertEqual(video.flatten().tolist(), list(range(100, 112)))
        self.assertEqual(audio.flatten().tolist(), list(range(100, 165)))

    def test_extender_aligns_after_freeze_trimming(self):
        source = latent()
        source["samples"].unbind()[0][:, :, 10:] = 9
        result, _ = LatentAVMaskedExtender().run(
            latent(offset=100), "extend_tail", 22 / 24, 24, 0, 0, True, 0,
            extendable_latent=source,
        )
        video, audio = result["samples"].unbind()
        self.assertEqual(video.flatten().tolist(), list(range(3, 8)) + list(range(105, 112)))
        self.assertEqual(audio.flatten().tolist(), list(range(17, 45)) + list(range(128, 165)))

    def test_extender_clamps_to_short_source_before_alignment(self):
        result, _ = LatentAVMaskedExtender().run(
            latent(offset=100), "extend_tail", 39 / 24, 24, 0, 0, False, 0,
            extendable_latent=latent(7, 37),
        )
        video, audio = result["samples"].unbind()
        self.assertEqual(video.flatten().tolist(), list(range(5)) + list(range(105, 112)))
        self.assertEqual(audio.flatten().tolist(), list(range(28)) + list(range(128, 165)))

    def test_zero_overlap_only_trims_unaligned_suffix(self):
        result, = LatentOverlappingConcatenator().run(
            24, 0, "crossfade", "crossfade", latent(), latent(offset=100),
        )
        video, audio = result["samples"].unbind()
        self.assertEqual(video.flatten().tolist(), list(range(10)) + list(range(100, 112)))
        self.assertEqual(audio.flatten().tolist(), list(range(57)) + list(range(100, 165)))


if __name__ == "__main__":
    unittest.main()
