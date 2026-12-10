import torch
from .latentops import unpack_samples, pack_samples
from .shared import CATEGORY


class LatentAVAmplitudeCorrector:

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "av_latent": ("LATENT", {}),
                "start_token": (
                    "INT",
                    {"default": 7, "min": 0, "max": 100000, "step": 1},
                ),
                "amplitude_scale": (
                    "FLOAT",
                    {"default": 0.857, "min": 0.0, "max": 2.0, "step": 0.001},
                ),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("av_latent",)

    SEARCH_ALIASES = [
        "latent amplitude correction",
        "DWD amplitude correction",
        "scale latent tokens",
    ]

    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Scales video latent deviations from each token's own mean, starting "
        "at start_token. Earlier tokens and audio are unchanged."
    )

    def run(self, av_latent, start_token=7, amplitude_scale=0.857):
        if av_latent is None:
            return (None,)

        samples = av_latent.get("samples")
        if samples is None:
            raise ValueError(
                "LatentAVAmplitudeCorrector: av_latent is missing 'samples'."
            )

        tensors = unpack_samples(samples)
        if not tensors:
            raise ValueError(
                "LatentAVAmplitudeCorrector: no sample tensors found."
            )

        video = tensors[0]
        if not isinstance(video, torch.Tensor):
            raise TypeError(
                "LatentAVAmplitudeCorrector: video samples must be a torch.Tensor."
            )
        if video.ndim < 3:
            raise ValueError(
                f"LatentAVAmplitudeCorrector: expected a temporal video tensor, "
                f"got shape {tuple(video.shape)}."
            )

        temporal_axis = 2 if video.ndim >= 3 else 0
        token_count = int(video.shape[temporal_axis])

        if start_token < 0 or start_token >= token_count:
            raise ValueError(
                f"LatentAVAmplitudeCorrector: start_token {start_token} is out "
                f"of range for {token_count} video tokens."
            )

        # Move time to the leading axis. Each token is normalized around its
        # own scalar mean over batch, channels and spatial dimensions.
        # Work in float32 for stable statistics, then restore the input dtype.
        tokens = video.movedim(temporal_axis, 0)
        tail = tokens[start_token:].to(dtype=torch.float32)
        reduce_dims = tuple(range(1, tail.ndim))
        token_means = tail.mean(dim=reduce_dims, keepdim=True)
        corrected_tail = token_means + (
            tail - token_means
        ) * float(amplitude_scale)

        corrected_tokens = tokens.clone()
        corrected_tokens[start_token:] = corrected_tail.to(dtype=video.dtype)
        corrected_video = corrected_tokens.movedim(0, temporal_axis)

        out_tensors = list(tensors)
        out_tensors[0] = corrected_video

        out_latent = av_latent.copy()
        out_latent["samples"] = pack_samples(samples, out_tensors)

        return (out_latent,)
