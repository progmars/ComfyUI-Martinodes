import logging
import threading
import uuid

import torch
import comfy.ldm.minimax.model as h3_model


_LOG = logging.getLogger("Martinodes.H3TimestepProbe")
_CAPTURED = set()
_CAPTURE_LOCK = threading.Lock()
_PATCHED = False


def _install_forward_probe():
    global _PATCHED
    if _PATCHED:
        return

    cls = h3_model.MiniMaxH3Model
    original = cls._forward

    def wrapped_forward(self, *args, **kwargs):
        # Current ComfyUI H3 signature:
        # _forward(x, timestep, context, transformer_options, minimax_payload,
        #          denoise_mask, audio_denoise_mask, ...)
        transformer_options = (
            args[3] if len(args) > 3
            else kwargs.get("transformer_options", {})
        )
        probe = transformer_options.get("martinodes_h3_timestep_probe")
        mode = probe.get("mode") if isinstance(probe, dict) else None

        call_args = args
        call_kwargs = kwargs
        if mode == "uniform":
            # Suppress per-row timestep construction inside _forward only.
            # The outer MiniMaxH3Model.forward still applies denoise_mask to
            # the predicted velocity, so the sampler's mask blend remains.
            if len(args) > 5:
                mutable = list(args)
                mutable[5] = None
                call_args = tuple(mutable)
            else:
                call_kwargs = dict(kwargs)
                call_kwargs["denoise_mask"] = None

        result = original(self, *call_args, **call_kwargs)

        if isinstance(probe, dict) and isinstance(result, (list, tuple)) and result:
            probe_id = probe.get("id", "unknown")
            with _CAPTURE_LOCK:
                first_capture = probe_id not in _CAPTURED
                if first_capture:
                    _CAPTURED.add(probe_id)

            if first_capture:
                video = result[0]
                token_index = int(probe.get("token_index", 7))
                if not torch.is_tensor(video) or video.ndim != 5:
                    _LOG.warning(
                        "H3 timestep probe %s: unexpected video output %s",
                        probe_id, type(video).__name__
                    )
                elif token_index < 0 or token_index >= video.shape[2]:
                    _LOG.warning(
                        "H3 timestep probe %s: token %d outside output temporal length %d",
                        probe_id, token_index, video.shape[2]
                    )
                else:
                    token = video[:, :, token_index].detach().float()
                    finite = torch.isfinite(token)
                    if bool(finite.any()):
                        values = token[finite]
                        mean = values.mean().item()
                        std = values.std(unbiased=False).item()
                        rms = values.square().mean().sqrt().item()
                        _LOG.warning(
                            "H3_TIMESTEP_PROBE id=%s mode=%s token=%d sigma=%s "
                            "mean=%.8g std=%.8g rms=%.8g finite=%d/%d",
                            probe_id,
                            mode,
                            token_index,
                            _probe_sigma(args, kwargs),
                            mean,
                            std,
                            rms,
                            int(finite.sum().item()),
                            token.numel(),
                        )
                    else:
                        _LOG.warning(
                            "H3 timestep probe %s: token %d contains no finite values",
                            probe_id, token_index
                        )

        return result

    cls._forward = wrapped_forward
    cls._martinodes_timestep_probe_installed = True
    _PATCHED = True


def _probe_sigma(args, kwargs):
    timestep = args[1] if len(args) > 1 else kwargs.get("timestep")
    if torch.is_tensor(timestep) and timestep.numel():
        return f"{float(timestep.flatten()[0].item()) / 1000.0:.8g}"
    return "unknown"


class H3TimestepProbe:
    """Clone an H3 model with a temporary timestep diagnostic and log first-call token statistics."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "mode": (["native_mask", "uniform_video_timestep"],),
                "token_index": ("INT", {"default": 7, "min": 0, "max": 4096}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "probe_id")
    FUNCTION = "apply"
    CATEGORY = "Martinodes/DWD"
    DESCRIPTION = (
        "Instruments the first H3 denoiser call and logs mean/std/RMS of one "
        "video latent token. uniform_video_timestep suppresses the per-row "
        "denoise-mask timestep only inside H3 _forward; the outer sampler mask "
        "is retained. Compare native_mask and uniform_video_timestep runs."
    )

    def apply(self, model, mode="native_mask", token_index=7):
        diffusion_model = getattr(getattr(model, "model", None), "diffusion_model", None)
        if not isinstance(diffusion_model, h3_model.MiniMaxH3Model):
            raise TypeError(
                "H3 Timestep Probe expects a MiniMax H3 MODEL. "
                f"Received {type(diffusion_model).__name__}."
            )

        _install_forward_probe()

        patched = model.clone()
        transformer_options = patched.model_options.setdefault("transformer_options", {})
        transformer_options = transformer_options.copy()
        probe_id = uuid.uuid4().hex[:12]
        transformer_options["martinodes_h3_timestep_probe"] = {
            "id": probe_id,
            "mode": "uniform" if mode == "uniform_video_timestep" else "native",
            "token_index": int(token_index),
        }
        patched.model_options["transformer_options"] = transformer_options

        _LOG.warning(
            "H3 timestep probe armed: id=%s mode=%s token=%d",
            probe_id, mode, int(token_index)
        )
        return (patched, probe_id)
