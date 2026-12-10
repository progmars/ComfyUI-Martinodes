import logging
import threading
import uuid

import torch
import comfy.ldm.minimax.model as h3_model


_LOG = logging.getLogger("Martinodes.H3TimestepProbe")
_CAPTURED = set()
_CAPTURE_LOCK = threading.Lock()
_PATCHED = False


def _replace_call_inputs(args, kwargs, transformer_options, denoise_mask):
    """Clone call containers while reusing the exact same input tensors."""
    call_args = list(args)
    call_kwargs = dict(kwargs)

    if len(call_args) > 3:
        call_args[3] = transformer_options
    else:
        call_kwargs["transformer_options"] = transformer_options

    if len(call_args) > 5:
        call_args[5] = denoise_mask
    else:
        call_kwargs["denoise_mask"] = denoise_mask

    return tuple(call_args), call_kwargs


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

        if mode == "compare":
            probe_id = probe.get("id", "unknown")
            with _CAPTURE_LOCK:
                first_compare = probe_id not in _CAPTURED
                if first_compare:
                    _CAPTURED.add(probe_id)

            if not first_compare:
                # The expensive paired comparison is performed only once per
                # probe/model execution. All later sampler steps run normally.
                native_options = dict(transformer_options)
                native_args, native_kwargs = _replace_call_inputs(
                    args, kwargs, native_options,
                    args[5] if len(args) > 5 else kwargs.get("denoise_mask")
                )
                return original(self, *native_args, **native_kwargs)

            # Both predictions use the same x/noise, sigma, context, payload,
            # audio, and mask. Only the internal video per-row timestep differs.
            native_options = dict(transformer_options)
            uniform_options = dict(transformer_options)

            native_args, native_kwargs = _replace_call_inputs(
                args, kwargs, native_options,
                args[5] if len(args) > 5 else kwargs.get("denoise_mask")
            )
            uniform_args, uniform_kwargs = _replace_call_inputs(
                args, kwargs, uniform_options, None
            )

            native_result = original(self, *native_args, **native_kwargs)
            uniform_result = original(self, *uniform_args, **uniform_kwargs)

            probe_id = probe.get("id", "unknown")
            token_index = int(probe.get("token_index", 7))
            _log_comparison(
                probe_id, token_index, _probe_sigma(args, kwargs),
                native_result, uniform_result
            )
            # Return native prediction so the sampler proceeds as usual.
            return native_result

        call_args, call_kwargs = args, kwargs
        if mode == "uniform":
            call_args, call_kwargs = _replace_call_inputs(
                args, kwargs, dict(transformer_options), None
            )
        elif mode == "native":
            call_args, call_kwargs = _replace_call_inputs(
                args, kwargs, dict(transformer_options),
                args[5] if len(args) > 5 else kwargs.get("denoise_mask")
            )

        result = original(self, *call_args, **call_kwargs)
        if isinstance(probe, dict) and isinstance(result, (list, tuple)) and result:
            probe_id = probe.get("id", "unknown")
            with _CAPTURE_LOCK:
                first_capture = probe_id not in _CAPTURED
                if first_capture:
                    _CAPTURED.add(probe_id)
            if first_capture:
                _log_single(probe_id, mode, int(probe.get("token_index", 7)),
                            _probe_sigma(args, kwargs), result)
        return result

    cls._forward = wrapped_forward
    cls._martinodes_timestep_probe_installed = True
    _PATCHED = True


def _token_stats(video, token_index):
    if not torch.is_tensor(video) or video.ndim != 5:
        return None, "unexpected video output"
    if token_index < 0 or token_index >= video.shape[2]:
        return None, f"token {token_index} outside temporal length {video.shape[2]}"

    token = video[:, :, token_index].detach().float()
    finite = torch.isfinite(token)
    if not bool(finite.any()):
        return None, "token contains no finite values"

    values = token[finite]
    return {
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "rms": values.square().mean().sqrt().item(),
        "finite": int(finite.sum().item()),
        "total": token.numel(),
        "tensor": token,
        "finite_mask": finite,
    }, None


def _log_single(probe_id, mode, token_index, sigma, result):
    stats, error = _token_stats(result[0], token_index)
    if error:
        _LOG.warning("H3_TIMESTEP_PROBE id=%s mode=%s: %s", probe_id, mode, error)
        return
    _LOG.warning(
        "H3_TIMESTEP_PROBE id=%s mode=%s token=%d sigma=%s "
        "mean=%.8g std=%.8g rms=%.8g finite=%d/%d",
        probe_id, mode, token_index, sigma,
        stats["mean"], stats["std"], stats["rms"],
        stats["finite"], stats["total"]
    )


def _log_comparison(probe_id, token_index, sigma, native_result, uniform_result):
    native, error_n = _token_stats(native_result[0], token_index)
    uniform, error_u = _token_stats(uniform_result[0], token_index)
    if error_n or error_u:
        _LOG.warning(
            "H3_TIMESTEP_COMPARE id=%s token=%d native_error=%s uniform_error=%s",
            probe_id, token_index, error_n, error_u
        )
        return

    mask = native["finite_mask"] & uniform["finite_mask"]
    a = native["tensor"][mask]
    b = uniform["tensor"][mask]
    diff = b - a
    native_norm = torch.linalg.vector_norm(a)
    diff_norm = torch.linalg.vector_norm(diff)
    relative_l2 = (diff_norm / native_norm.clamp_min(1e-12)).item()
    cosine = torch.nn.functional.cosine_similarity(
        a.reshape(1, -1), b.reshape(1, -1), dim=1, eps=1e-12
    ).item()
    max_abs = diff.abs().max().item() if diff.numel() else 0.0

    _LOG.warning(
        "H3_TIMESTEP_COMPARE id=%s token=%d sigma=%s "
        "native_std=%.8g uniform_std=%.8g relative_l2=%.8g "
        "cosine=%.8g max_abs=%.8g native_mean=%.8g uniform_mean=%.8g "
        "finite=%d",
        probe_id, token_index, sigma,
        native["std"], uniform["std"], relative_l2,
        cosine, max_abs, native["mean"], uniform["mean"],
        int(mask.sum().item())
    )


def _probe_sigma(args, kwargs):
    timestep = args[1] if len(args) > 1 else kwargs.get("timestep")
    if torch.is_tensor(timestep) and timestep.numel():
        return f"{float(timestep.flatten()[0].item()) / 1000.0:.8g}"
    return "unknown"


class H3TimestepProbe:
    """Compare native and uniform internal H3 video timesteps on identical inputs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "mode": ([
                    "compare_same_call",
                    "native_mask",
                    "uniform_video_timestep",
                ],),
                "token_index": ("INT", {"default": 7, "min": 0, "max": 4096}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "probe_id")
    FUNCTION = "apply"
    CATEGORY = "Martinodes/DWD"
    DESCRIPTION = (
        "compare_same_call runs H3 _forward twice on the exact same inputs, "
        "once with native per-row mask timesteps and once with a uniform video "
        "timestep. It logs relative L2, cosine similarity, max absolute delta, "
        "and token statistics. The native prediction is returned to the sampler."
    )

    def apply(self, model, mode="compare_same_call", token_index=7):
        diffusion_model = getattr(getattr(model, "model", None), "diffusion_model", None)
        if not isinstance(diffusion_model, h3_model.MiniMaxH3Model):
            raise TypeError(
                "H3 Timestep Probe expects a MiniMax H3 MODEL. "
                f"Received {type(diffusion_model).__name__}."
            )

        _install_forward_probe()
        patched = model.clone()
        transformer_options = patched.model_options.setdefault("transformer_options", {}).copy()
        probe_id = uuid.uuid4().hex[:12]
        mode_map = {
            "compare_same_call": "compare",
            "native_mask": "native",
            "uniform_video_timestep": "uniform",
        }
        internal_mode = mode_map[mode]
        transformer_options["martinodes_h3_timestep_probe"] = {
            "id": probe_id,
            "mode": internal_mode,
            "token_index": int(token_index),
        }
        patched.model_options["transformer_options"] = transformer_options

        _LOG.warning(
            "H3 timestep probe armed: id=%s mode=%s token=%d",
            probe_id, mode, int(token_index)
        )
        return (patched, probe_id)
