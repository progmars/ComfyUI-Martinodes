import math

import node_helpers

from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE
from .latentops import unpack_samples


class MinimaxH3LatentGuideConditioningInjector:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "reference_av_latent": ("LATENT",),
                "guide_av_latent": ("LATENT",),
                "frame_index": ("INT", {
                    "default": 0,
                    "min": -9999,
                    "max": 9999,
                    "step": 1,
                }),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "run"
    CATEGORY = "martinodes"

    def run(self, conditioning, reference_av_latent, guide_av_latent, frame_index):
        if conditioning is None:
            raise ValueError("conditioning is required.")
        
        if guide_av_latent is None:
            return (conditioning,)
        
        target_samples = reference_av_latent.get("samples")
        guide_samples = guide_av_latent.get("samples")
        if target_samples is None or guide_samples is None:
            raise ValueError("Both latent inputs must contain 'samples'.")

        target_streams = unpack_samples(target_samples)
        guide_streams = unpack_samples(guide_samples)

        if (
            len(target_streams) != 2
            or target_streams[0].ndim != 5
            or target_streams[0].shape[1] != 24
            or target_streams[1].ndim != 4
        ):
            raise ValueError(
                "reference_av_latent must be a MiniMax H3 AV latent "
                "with video [B,24,T,H,W] and audio streams."
            )

        if len(guide_streams) == 2:
            guide_video, guide_audio = guide_streams
        elif len(guide_streams) == 1:
            guide = guide_streams[0]
            if guide.ndim == 5 and guide.shape[1] == 24:
                guide_video, guide_audio = guide, None
            elif guide.ndim == 4 and guide.shape[1] == 32 and guide.shape[2] == 2:
                guide_video, guide_audio = None, guide
            else:
                raise ValueError(
                    "guide_av_latent must be an H3 video latent [B,24,T,H,W], "
                    "audio latent [B,32,2,T], or nested AV latent."
                )
        else:
            raise ValueError(
                "guide_av_latent must contain one stream or a nested video/audio pair."
            )

        target_video, target_audio = target_streams
        if target_audio.ndim != 4 or target_audio.shape[1] != 32 or target_audio.shape[2] != 2:
            raise ValueError(
                "reference_av_latent audio stream must have shape [B,32,2,T]."
            )

        target_frame_count = sum(
            FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)]
            for k in range(target_video.shape[2])
        )

        guide_frame_count = 1
        if guide_video is not None:
            if guide_video.ndim != 5 or guide_video.shape[1] != 24:
                raise ValueError(
                    "Guide video latent must have shape [B,24,T,H,W]."
                )
            if guide_video.shape[2] < 2 or (guide_video.shape[2] - 2) % 5 != 0:
                raise ValueError(
                    "Guide video latent has an invalid temporal length. "
                    "MiniMax H3 video latents must contain 2 + 5*n tokens."
                )
            if guide_video.shape[0] != target_video.shape[0]:
                raise ValueError("Guide and target video batch sizes must match.")
            if guide_video.shape[3:] != target_video.shape[3:]:
                raise ValueError(
                    "Guide and target video latent spatial dimensions must match."
                )
            guide_frame_count = sum(
                FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)]
                for k in range(guide_video.shape[2])
            )

        if guide_audio is not None:
            if guide_audio.ndim != 4 or guide_audio.shape[1] != 32 or guide_audio.shape[2] != 2:
                raise ValueError(
                    "Guide audio latent must have shape [B,32,2,T]."
                )
            if guide_audio.shape[0] != target_audio.shape[0]:
                raise ValueError("Guide and target audio batch sizes must match.")

        resolved_frame_index = (
            frame_index if frame_index >= 0 else target_frame_count + frame_index
        )

        if (
            resolved_frame_index < 0
            or resolved_frame_index + guide_frame_count > target_frame_count
        ):
            if guide_frame_count == 1:
                raise ValueError(
                    f"frame_index {frame_index} is outside the target video's "
                    f"{target_frame_count} frames."
                )
            raise ValueError(
                f"A {guide_frame_count}-frame guide starting at frame_index "
                f"{frame_index} does not fit in the target video's "
                f"{target_frame_count} frames."
            )

        keyframe = {"resolved_frame_index": resolved_frame_index}

        cond_device = conditioning[0][0].device
        cond_dtype = conditioning[0][0].dtype

        if guide_video is not None:
            keyframe["latent"] = guide_video.to(
                device=cond_device, dtype=cond_dtype
            )

        if guide_audio is not None:
            max_audio_tokens = math.floor(
                target_audio.shape[-1] - FRAME_RESCALE * resolved_frame_index
            )
            if max_audio_tokens < 1:
                raise ValueError(
                    f"frame_index {frame_index} is past the end of the "
                    "target video's audio track."
                )
            if guide_audio.shape[-1] > max_audio_tokens:
                guide_audio = guide_audio[..., :max_audio_tokens].clone()
            keyframe["audio_latent"] = guide_audio.to(
                device=cond_device, dtype=cond_dtype
            )

        keyframes = list(conditioning[0][1].get("minimax_keyframes", []))
        keyframes.append(keyframe)
        out_conditioning = node_helpers.conditioning_set_values(
            conditioning, {"minimax_keyframes": keyframes}
        )

        return (out_conditioning,)
