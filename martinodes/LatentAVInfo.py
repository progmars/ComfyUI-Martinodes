import torch
from .latentops import unpack_samples
from .shared import CATEGORY, MINIMAX_H3_PARAMS as VIDEO_MODEL_PARAMS


class LatentAVInfo:

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "av_latent": ("LATENT", {}),
            },
            "optional": {
                "detail_tokens": (
                    "INT",
                    {
                        "default": 8,
                        "min": 1,
                        "max": 32,
                        "step": 1,
                    },
                ),
                "reference_latent": ("LATENT", {}),
            },
        }

    RETURN_TYPES = (
        "LATENT", "INT", "STRING", "INT", "INT", "STRING", "STRING", "STRING"
    )
    RETURN_NAMES = (
        "av_latent",
        "frames",
        "video_resolution",
        "video_tokens",
        "audio_tokens",
        "mask_info",
        "latent_stats",
        "latent_compare",
    )
 
    SEARCH_ALIASES = ["av latent info", "latent info", "video audio latent info"]

    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Displays basic info for a combined AV latent: frame count, video resolution, token counts, and mask information."

    def run(self, av_latent, detail_tokens=8, reference_latent=None):
        if av_latent is None:
            return (av_latent, 0, "", 0, 0, "", "", "")

        samples = av_latent.get("samples", None)
        if samples is None:
            raise Exception("av_latent is missing samples.")

        tensors = unpack_samples(samples)

        video_tensor = tensors[0]
        dims_v = len(video_tensor.shape)
        t_dim_v = 2 if dims_v >= 3 else 0
        video_tokens = int(video_tensor.shape[t_dim_v])

        batch_size = video_tensor.shape[0] if video_tensor.ndim > 1 else 1
        latent_h = int(video_tensor.shape[-2])
        latent_w = int(video_tensor.shape[-1])
        video_resolution = f"{latent_w}x{latent_h}"

        params = VIDEO_MODEL_PARAMS
        frame_multi = params["frame_multi"]
        frame_offset = params["frame_offset"]
        min_latent_temporal_tokens = params["min_latent_temporal_tokens"]
        single_token_frames = params["single_token_frames"]

        if video_tokens == 1:
            frames = single_token_frames
        elif video_tokens <= min_latent_temporal_tokens:
            frames = frame_offset
        else:
            k = (float(video_tokens) - min_latent_temporal_tokens) / frame_offset
            frames = int(round(k * frame_multi + frame_offset))

        audio_tokens = 0
        if len(tensors) >= 2:
            audio_tensor = tensors[1]
            audio_tokens = int(audio_tensor.shape[-1])

        # Latent mask information
        noise_mask = av_latent.get("noise_mask", None)

        if noise_mask is None:
            mask_info = "None"
        else:
            mask_tensors = unpack_samples(noise_mask)

            if len(mask_tensors) == 0:
                mask_info = "None"
            else:
                parts = []

                for idx, m in enumerate(mask_tensors):
                    if not isinstance(m, torch.Tensor):
                        parts.append(f"item_{idx}: {type(m).__name__}")
                        continue

                    if m.numel() == 0:
                        parts.append(f"item_{idx}: empty")
                        continue

                    if len(mask_tensors) == 2:
                        label = "video" if idx == 0 else "audio"
                    elif len(mask_tensors) == 1:
                        label = "video"
                    else:
                        label = f"mask_{idx}"

                    min_val = round(float(m.min().item()), 3)
                    max_val = round(float(m.max().item()), 3)

                    val_str = (
                        f"all {min_val}"
                        if min_val == max_val
                        else f"range: {min_val}..{max_val}"
                    )

                    region_info = self.describe_mask_regions(
                        m, label, batch_size, video_tokens, audio_tokens
                    )
                    shape_info = self.describe_mask_shape(
                        m, label, batch_size, video_tokens
                    )

                    region_str = (
                        f", regions: {region_info}"
                        if region_info is not None
                        else ""
                    )

                    parts.append(
                        f"{label}: {shape_info} ({val_str}{region_str})"
                    )

                mask_info = ", ".join(parts) if parts else "None"

        # Latent statistics for debugging
        stats_parts = []

        stats_parts.append(
            self.describe_tensor_stats(
                video_tensor,
                "VIDEO",
                temporal_axis=t_dim_v,
                detail_tokens=detail_tokens,
            )
        )

        if len(tensors) >= 2:
            stats_parts.append(
                self.describe_tensor_stats(
                    tensors[1],
                    "AUDIO",
                    temporal_axis=tensors[1].ndim - 1,
                    detail_tokens=detail_tokens,
                )
            )

        latent_stats = "\n\n".join(stats_parts)

        latent_compare = self.compare_video_latents(
            av_latent,
            reference_latent,
            detail_tokens=detail_tokens,
        )

        return (
            av_latent,
            frames,
            video_resolution,
            video_tokens,
            audio_tokens,
            mask_info,
            latent_stats,
            latent_compare,
        )


    @staticmethod
    def compare_video_latents(av_latent, reference_latent, detail_tokens=8):
        """
        Compare each adapter's token 7 against its own masked prefix (tokens 0-6).
        Absolute latent values are not compared across adapters because their
        decoder/adapter distributions can have a systematic brightness offset.
        """
        if reference_latent is None:
            return "No reference_latent connected."

        samples_a = av_latent.get("samples") if av_latent is not None else None
        samples_b = reference_latent.get("samples") if reference_latent is not None else None

        if samples_a is None or samples_b is None:
            return "One of the latents is missing samples."

        tensors_a = unpack_samples(samples_a)
        tensors_b = unpack_samples(samples_b)

        if len(tensors_a) < 1 or len(tensors_b) < 1:
            return "Could not unpack video tensors from both latents."

        video_a = tensors_a[0]
        video_b = tensors_b[0]

        if not isinstance(video_a, torch.Tensor) or not isinstance(video_b, torch.Tensor):
            return "Unsupported video tensor type."

        if tuple(video_a.shape) != tuple(video_b.shape):
            return (
                "Video tensor shape mismatch: "
                f"av_latent={tuple(video_a.shape)}, "
                f"reference_latent={tuple(video_b.shape)}"
            )

        temporal_axis = 2 if video_a.ndim >= 3 else 0
        a = video_a.detach().to(device="cpu", dtype=torch.float32)
        b = video_b.detach().to(device="cpu", dtype=torch.float32)

        token_count = int(a.shape[temporal_axis])
        if token_count < 8:
            return (
                f"Need at least 8 video tokens (masked prefix 0-6 and token 7); "
                f"got {token_count}."
            )

        a = a.movedim(temporal_axis, 0).reshape(token_count, -1)
        b = b.movedim(temporal_axis, 0).reshape(token_count, -1)

        def region_stats(x):
            # Pool all values from the seven-token masked prefix.
            masked = x[:7].reshape(-1)
            token7 = x[7]

            masked_mean = masked.mean().item()
            masked_std = masked.std(unbiased=False).item()
            masked_rms = torch.sqrt(torch.mean(masked * masked)).item()

            token_mean = token7.mean().item()
            token_std = token7.std(unbiased=False).item()
            token_rms = torch.sqrt(torch.mean(token7 * token7)).item()

            eps = 1e-12
            return {
                "masked_mean": masked_mean,
                "masked_std": masked_std,
                "masked_rms": masked_rms,
                "token_mean": token_mean,
                "token_std": token_std,
                "token_rms": token_rms,
                "mean_delta": token_mean - masked_mean,
                "std_delta": token_std - masked_std,
                "rms_delta": token_rms - masked_rms,
                "mean_delta_over_masked_rms": (token_mean - masked_mean) / max(masked_rms, eps),
                "std_ratio": token_std / max(masked_std, eps),
                "rms_ratio": token_rms / max(masked_rms, eps),
            }

        stats_a = region_stats(a)
        stats_b = region_stats(b)

        n = max(1, min(int(detail_tokens), 32))
        indices = list(range(min(n, token_count)))
        tail_start = max(n, token_count - n)
        indices.extend(range(tail_start, token_count))
        indices = sorted(set(indices))

        lines = [
            "VIDEO RELATIVE TRANSITION COMPARISON:",
            "  For each adapter independently: masked prefix tokens 0-6 vs first generated token 7.",
            "  Absolute latent values are NOT compared between adapters.",
            "",
            "  Metric                              av_latent       reference_latent",
        ]

        metric_labels = (
            ("masked_mean", "masked mean"),
            ("token_mean", "token 7 mean"),
            ("mean_delta", "token 7 mean - masked mean"),
            ("mean_delta_over_masked_rms", "mean delta / masked RMS"),
            ("masked_std", "masked std"),
            ("token_std", "token 7 std"),
            ("std_delta", "token 7 std - masked std"),
            ("std_ratio", "token 7 std / masked std"),
            ("masked_rms", "masked RMS"),
            ("token_rms", "token 7 RMS"),
            ("rms_delta", "token 7 RMS - masked RMS"),
            ("rms_ratio", "token 7 RMS / masked RMS"),
        )

        for key, label in metric_labels:
            lines.append(
                f"  {label:34s} {stats_a[key]:14.6f} {stats_b[key]:18.6f}"
            )

        lines.extend([
            "",
            "  Per-token stats relative to each adapter's own masked prefix",
            "  (mean_rel=(token_mean-masked_mean)/masked_RMS; std/rms are ratios):",
            "    token   A_mean_rel A_std_ratio A_rms_ratio   B_mean_rel B_std_ratio B_rms_ratio",
        ])

        for idx in indices:
            ta = a[idx]
            tb = b[idx]

            mean_rel_a = (
                ta.mean().item() - stats_a["masked_mean"]
            ) / max(stats_a["masked_rms"], 1e-12)
            std_ratio_a = (
                ta.std(unbiased=False).item()
                / max(stats_a["masked_std"], 1e-12)
            )
            rms_ratio_a = (
                torch.sqrt(torch.mean(ta * ta)).item()
                / max(stats_a["masked_rms"], 1e-12)
            )

            mean_rel_b = (
                tb.mean().item() - stats_b["masked_mean"]
            ) / max(stats_b["masked_rms"], 1e-12)
            std_ratio_b = (
                tb.std(unbiased=False).item()
                / max(stats_b["masked_std"], 1e-12)
            )
            rms_ratio_b = (
                torch.sqrt(torch.mean(tb * tb)).item()
                / max(stats_b["masked_rms"], 1e-12)
            )

            lines.append(
                f"    {idx:5d}  "
                f"{mean_rel_a:11.6f} {std_ratio_a:11.6f} {rms_ratio_a:11.6f} "
                f"{mean_rel_b:11.6f} {std_ratio_b:11.6f} {rms_ratio_b:11.6f}"
            )

        if token_count > 2 * n:
            lines.append(
                f"    ... {token_count - 2 * n} middle tokens omitted ..."
            )

        return "\n".join(lines)

    @staticmethod
    def describe_tensor_stats(tensor, label, temporal_axis, detail_tokens=8):
        """
        Reports global and per-temporal-token latent statistics.

        mean/std/rms describe the latent values of each token.
        delta_rms describes the element-wise difference from the previous token.
        delta_ratio normalizes that difference by the average RMS of both tokens.
        """

        if not isinstance(tensor, torch.Tensor):
            return f"{label}: unsupported tensor type {type(tensor).__name__}"

        if tensor.numel() == 0:
            return f"{label}: empty tensor"

        # Move to CPU float32 for stable and comparable statistics.
        x = tensor.detach().to(device="cpu", dtype=torch.float32)

        if temporal_axis < 0:
            temporal_axis += x.ndim

        if temporal_axis < 0 or temporal_axis >= x.ndim:
            return f"{label}: invalid temporal axis {temporal_axis}"

        # [T, all other dimensions flattened]
        x = x.movedim(temporal_axis, 0).reshape(x.shape[temporal_axis], -1)

        token_count = x.shape[0]

        if token_count == 0:
            return f"{label}: no temporal tokens"

        token_mean = x.mean(dim=1)
        token_std = x.std(dim=1, unbiased=False)
        token_rms = torch.sqrt(torch.mean(x * x, dim=1))

        global_mean = float(x.mean().item())
        global_std = float(x.std(unbiased=False).item())
        global_rms = float(torch.sqrt(torch.mean(x * x)).item())

        lines = [
            f"{label}:",
            f"  shape: {tuple(tensor.shape)}, dtype: {tensor.dtype}",
            f"  temporal_axis: {temporal_axis}, tokens: {token_count}",
            (
                f"  global: mean={global_mean:.6f}, "
                f"std={global_std:.6f}, rms={global_rms:.6f}"
            ),
        ]

        if token_count > 1:
            # Element-wise difference between consecutive temporal tokens.
            delta = x[1:] - x[:-1]
            delta_rms = torch.sqrt(torch.mean(delta * delta, dim=1))

            # Normalize each difference by the average RMS of its two tokens.
            scale = (token_rms[1:] + token_rms[:-1]) * 0.5
            delta_ratio = delta_rms / scale.clamp_min(1e-12)

            lines.append(
                "  adjacent delta RMS: "
                f"mean={delta_rms.mean().item():.6f}, "
                f"max={delta_rms.max().item():.6f}, "
                f"max_ratio={delta_ratio.max().item():.6f}"
            )

            # Show the largest discontinuities, useful for locating a seam.
            top_count = min(5, delta_rms.numel())
            top_indices = torch.topk(
                delta_rms, k=top_count
            ).indices.tolist()

            top_indices.sort()

            lines.append("  largest adjacent differences:")
            for idx in top_indices:
                lines.append(
                    f"    {idx}->{idx + 1}: "
                    f"delta_rms={delta_rms[idx].item():.6f}, "
                    f"ratio={delta_ratio[idx].item():.6f}"
                )

        # Print first and last N tokens.
        n = max(1, min(int(detail_tokens), 32))
        indices = list(range(min(n, token_count)))

        tail_start = max(n, token_count - n)
        indices.extend(range(tail_start, token_count))
        indices = sorted(set(indices))

        lines.append("  per-token statistics:")
        lines.append(
            "    token       mean          std           rms"
            "           delta_rms      delta_ratio"
        )

        for idx in indices:
            if idx == 0:
                delta_str = "       -             -"
            else:
                d = torch.sqrt(torch.mean((x[idx] - x[idx - 1]) ** 2))
                scale = (token_rms[idx] + token_rms[idx - 1]) * 0.5
                ratio = d / scale.clamp_min(1e-12)

                delta_str = (
                    f"{d.item():.6f}      {ratio.item():.6f}"
                )

            lines.append(
                f"    {idx:5d}  "
                f"{token_mean[idx].item():.6f}  "
                f"{token_std[idx].item():.6f}  "
                f"{token_rms[idx].item():.6f}  "
                f"{delta_str}"
            )

        if token_count > 2 * n:
            lines.append(
                f"    ... {token_count - 2 * n} middle tokens omitted ..."
            )

        return "\n".join(lines)
    

    @staticmethod
    def describe_mask_shape(mask, label, batch_size, video_tokens):
        shape = mask.shape
        if label == "video":
            if mask.ndim == 4 and shape[0] == batch_size * video_tokens and shape[1] == 1:
                return (
                    f"batch={batch_size}, video_tokens={video_tokens}, "
                    f"channels={shape[1]}, latent_resolution={shape[3]}x{shape[2]}"
                )
            if mask.ndim == 4 and shape[0] == batch_size and shape[1] == video_tokens:
                return (
                    f"batch={shape[0]}, video_tokens={shape[1]}, "
                    f"latent_resolution={shape[3]}x{shape[2]} (no channel axis)"
                )
            if mask.ndim == 5 and shape[0] == batch_size and shape[1] == video_tokens:
                return (
                    f"batch={shape[0]}, video_tokens={shape[1]}, channels={shape[2]}, "
                    f"latent_resolution={shape[4]}x{shape[3]}"
                )
            if mask.ndim == 5 and shape[0] == batch_size and shape[2] == video_tokens:
                return (
                    f"batch={shape[0]}, channels={shape[1]}, video_tokens={shape[2]}, "
                    f"latent_resolution={shape[4]}x{shape[3]}"
                )
        elif label == "audio":
            if mask.ndim == 4:
                return (
                    f"batch={shape[0]}, channels={shape[1]}, frequency_bins={shape[2]}, "
                    f"audio_tokens={shape[3]}"
                )
            if mask.ndim == 3:
                return f"batch={shape[0]}, frequency_bins={shape[1]}, audio_tokens={shape[2]}"
            if mask.ndim == 2:
                return f"frequency_bins={shape[0]}, audio_tokens={shape[1]}"

        return ", ".join(f"axis{axis}={size}" for axis, size in enumerate(shape))


    @staticmethod
    def mask_temporal_values(mask, label, batch_size, video_tokens, audio_tokens):
        if label == "video":
            if mask.ndim == 4:
                if mask.shape[1] == 1 and mask.shape[0] == batch_size * video_tokens:
                    mask = mask.reshape(batch_size, video_tokens, 1, *mask.shape[-2:])
                elif mask.shape[0] == batch_size and mask.shape[1] == video_tokens:
                    mask = mask.unsqueeze(2)
                else:
                    return None
            elif mask.ndim == 5:
                if mask.shape[0] != batch_size:
                    return None
                if mask.shape[1] == 1 and mask.shape[2] == video_tokens:
                    mask = mask.permute(0, 2, 1, 3, 4)
                elif mask.shape[1] != video_tokens:
                    return None
            else:
                return None
            time_axis = 1
            time_tokens = video_tokens
        elif label == "audio" and mask.ndim >= 2:
            time_axis = mask.ndim - 1
            time_tokens = audio_tokens
        else:
            return None

        if mask.shape[time_axis] != time_tokens:
            return None

        per_time = mask.movedim(time_axis, -1).reshape(-1, time_tokens)
        return per_time.amin(dim=0).tolist(), per_time.amax(dim=0).tolist()


    @staticmethod
    def describe_mask_regions(mask, label, batch_size, video_tokens, audio_tokens):
        temporal_values = LatentAVInfo.mask_temporal_values(
            mask, label, batch_size, video_tokens, audio_tokens
        )
        if temporal_values is None:
            return None

        minima, maxima = temporal_values
        regions = []
        start = 0

        def category(min_value, max_value):
            if max_value <= 1e-6:
                return "keep"
            if min_value >= 1.0 - 1e-6:
                return "regenerate"
            return "blend"

        while start < len(minima):
            region_category = category(minima[start], maxima[start])
            end = start + 1
            while end < len(minima) and category(minima[end], maxima[end]) == region_category:
                end += 1

            region_min = min(minima[start:end])
            region_max = max(maxima[start:end])
            unit = "frames" if label == "video" else "tokens"
            value_info = (
                f"mask {region_min:.3g}"
                if region_min == region_max
                else f"mask {region_min:.3g}..{region_max:.3g}"
            )
            regions.append(
                f"{region_category} {unit} {start}-{end - 1} ({value_info})"
            )
            start = end

        return "; ".join(regions) if regions else "empty"
