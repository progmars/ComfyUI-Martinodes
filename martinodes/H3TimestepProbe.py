import logging
import threading
import uuid

import torch
import comfy.ldm.minimax.model as h3_model


_LOG = logging.getLogger("Martinodes.H3TimestepProbe")
_CAPTURED = set()
_CALL_COUNTS = {}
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
            sigma_value = _probe_sigma_value(args, kwargs)
            target_call = int(probe.get("compare_call_index", 2))
            with _CAPTURE_LOCK:
                call_number = _CALL_COUNTS.get(probe_id, 0) + 1
                _CALL_COUNTS[probe_id] = call_number
                should_compare = (
                    probe_id not in _CAPTURED and call_number == target_call
                )
                if should_compare:
                    _CAPTURED.add(probe_id)

            if not should_compare:
                # Count actual MiniMaxH3Model._forward invocations, not sampler
                # steps. This works with short distilled schedules even when
                # no invocation reaches a chosen sigma threshold.
                if call_number <= target_call:
                    _LOG.warning(
                        "H3_TIMESTEP_CALL id=%s call=%d target_call=%d sigma=%s",
                        probe_id, call_number, target_call,
                        f"{sigma_value:.8g}" if sigma_value is not None else "unknown"
                    )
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

            token_index = int(probe.get("token_index", 7))
            actual_sigma = _probe_sigma(args, kwargs)
            _LOG.warning(
                "H3_TIMESTEP_COMPARE_TRIGGER id=%s target_sigma=%.8g actual_sigma=%s",
                probe_id, target_sigma, actual_sigma
            )
            _log_comparison(
                probe_id, token_index, actual_sigma,
                native_result, uniform_result
            )
            _LOG.warning(
                "H3_TIMESTEP_MASK id=%s sigma=%s %s",
                probe_id, actual_sigma, _mask_diagnostics(args, kwargs)
            )
            _LOG.warning(
                "H3_TIMESTEP_FULL_VIDEO id=%s %s",
                probe_id,
                _full_video_comparison(native_result[0], uniform_result[0])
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


def _mask_diagnostics(args, kwargs):
    denoise_mask = args[5] if len(args) > 5 else kwargs.get("denoise_mask")
    if denoise_mask is None:
        return "mask=None"

    if not torch.is_tensor(denoise_mask):
        return f"mask_type={type(denoise_mask).__name__}"

    mask = denoise_mask.detach().to(torch.float32)
    raw_min = mask.min().item()
    raw_max = mask.max().item()
    raw_mean = mask.mean().item()

    x = args[0] if len(args) > 0 else kwargs.get("x")
    if not isinstance(x, (list, tuple)) or not x or not torch.is_tensor(x[0]):
        return (
            f"mask_shape={tuple(mask.shape)} mask_min={raw_min:.8g} "
            f"mask_max={raw_max:.8g} mask_mean={raw_mean:.8g} "
            "rows=unavailable"
        )

    video_x = x[0]
    latent_t, lat_h, lat_w = video_x.shape[2:5]
    try:
        row_mask = h3_model.mask_row_values(
            mask[0, 0], latent_t, lat_h, lat_w
        )
        if row_mask is None:
            row_text = "all_generate"
            timestep_text = "uniform_video"
        else:
            unique_m, counts_m = torch.unique(row_mask, return_counts=True)
            sigma = _probe_sigma(args, kwargs)
            timestep = float(sigma) if sigma != "unknown" else None
            if timestep is None:
                timestep_text = "unknown"
            else:
                t_v = 1.0 - timestep
                t_pin_v = max(t_v, float(h3_model.VISUAL_COND_TIMESTEP))
                rows_t = (1.0 - row_mask * timestep).clamp(max=t_pin_v)
                unique_t, counts_t = torch.unique(rows_t, return_counts=True)
                timestep_text = ",".join(
                    f"{v.item():.6g}:{n.item()}" for v, n in zip(unique_t, counts_t)
                )
            row_text = ",".join(
                f"{v.item():.6g}:{n.item()}" for v, n in zip(unique_m, counts_m)
            )
    except Exception as exc:
        row_text = f"error:{type(exc).__name__}:{exc}"
        timestep_text = "unavailable"

    return (
        f"mask_shape={tuple(mask.shape)} mask_min={raw_min:.8g} "
        f"mask_max={raw_max:.8g} mask_mean={raw_mean:.8g} "
        f"row_mask_values[count]=[{row_text}] "
        f"row_timestep_values[count]=[{timestep_text}]"
    )


def _full_video_comparison(native_video, uniform_video):
    if not torch.is_tensor(native_video) or not torch.is_tensor(uniform_video):
        return "video_compare=invalid_tensor"
    if native_video.shape != uniform_video.shape:
        return (
            f"video_compare=shape_mismatch native_shape={tuple(native_video.shape)} "
            f"uniform_shape={tuple(uniform_video.shape)}"
        )

    a = native_video.detach().float()
    b = uniform_video.detach().float()
    finite = torch.isfinite(a) & torch.isfinite(b)
    if not bool(finite.any()):
        return "video_compare=no_finite_values"

    av = a[finite]
    bv = b[finite]
    delta = bv - av
    rel = (
        torch.linalg.vector_norm(delta)
        / torch.linalg.vector_norm(av).clamp_min(1e-12)
    ).item()
    cosine = torch.nn.functional.cosine_similarity(
        av.reshape(1, -1), bv.reshape(1, -1), dim=1, eps=1e-12
    ).item()
    max_abs = delta.abs().max().item()
    return (
        f"video_shape={tuple(a.shape)} video_relative_l2={rel:.8g} "
        f"video_cosine={cosine:.8g} video_max_abs={max_abs:.8g} "
        f"video_finite={int(finite.sum().item())}/{finite.numel()}"
    )


def _probe_sigma_value(args, kwargs):
    timestep = args[1] if len(args) > 1 else kwargs.get("timestep")
    if torch.is_tensor(timestep) and timestep.numel():
        return float(timestep.flatten()[0].item()) / 1000.0
    return None


def _probe_sigma(args, kwargs):
    value = _probe_sigma_value(args, kwargs)
    return f"{value:.8g}" if value is not None else "unknown"


class H3TimestepProbe:
    """Compare native and uniform internal H3 video timesteps on identical inputs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "mode": ([
                    "compare_call_index",
                    "native_mask",
                    "uniform_video_timestep",
                ],),
                "token_index": ("INT", {"default": 7, "min": 0, "max": 4096}),
                "compare_call_index": ("INT", {"default": 2, "min": 1, "max": 128}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "probe_id")
    FUNCTION = "apply"
    CATEGORY = "Martinodes/DWD"
    DESCRIPTION = (
        "At the selected 1-based MiniMaxH3Model._forward invocation, "
        "runs H3 _forward twice on identical inputs: once with native per-row "
        "mask timesteps and once with a uniform video timestep. Logs the actual "
        "sigma, token prediction comparison, mask row/timestep distribution, "
        "and full-video comparison. The native prediction is returned."
    )

    def apply(self, model, mode="compare_call_index", token_index=7, compare_call_index=2):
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
            "compare_call_index": "compare",
            "native_mask": "native",
            "uniform_video_timestep": "uniform",
        }
        internal_mode = mode_map[mode]
        transformer_options["martinodes_h3_timestep_probe"] = {
            "id": probe_id,
            "mode": internal_mode,
            "token_index": int(token_index),
            "compare_call_index": int(compare_call_index),
        }
        patched.model_options["transformer_options"] = transformer_options

        _LOG.warning(
            "H3 timestep probe armed: id=%s mode=%s token=%d compare_call_index=%d",
            probe_id, mode, int(token_index), int(compare_call_index)
        )
        return (patched, probe_id)
