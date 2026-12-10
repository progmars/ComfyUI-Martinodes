import threading

import comfy.ldm.minimax.model as h3_model


_PATCH_LOCK = threading.Lock()
_PATCHED = False
_ALIGNER_OPTION = "martinodes_h3_uniform_video_timestep"


def _replace_video_mask(args, kwargs):
    """Call _forward with no per-row video mask, preserving every other input."""
    call_args = list(args)
    call_kwargs = dict(kwargs)

    # MiniMaxH3Model._forward signature:
    # (x, timestep, context, transformer_options={}, minimax_payload=None,
    #  denoise_mask=None, audio_denoise_mask=None, **kwargs)
    if len(call_args) > 5:
        call_args[5] = None
    else:
        call_kwargs["denoise_mask"] = None

    return tuple(call_args), call_kwargs


def _install_timestep_aligner():
    global _PATCHED
    with _PATCH_LOCK:
        if _PATCHED:
            return

        cls = h3_model.MiniMaxH3Model
        original_forward = cls._forward

        def aligned_forward(self, *args, **kwargs):
            transformer_options = (
                args[3] if len(args) > 3
                else kwargs.get("transformer_options", {})
            )
            if isinstance(transformer_options, dict) and transformer_options.get(_ALIGNER_OPTION):
                args, kwargs = _replace_video_mask(args, kwargs)
            return original_forward(self, *args, **kwargs)

        cls._forward = aligned_forward
        cls._martinodes_timestep_aligner_installed = True
        _PATCHED = True


class H3TimestepAligner:
    """Align preserved-prefix and generated-tail video timestep conditioning."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "Martinodes/DWD"
    DESCRIPTION = (
        "Makes all video tokens use the current sampling timestep inside "
        "MiniMax H3 _forward, instead of assigning the preserved prefix its "
        "visual-conditioning timestep. The sampler's original denoise mask "
        "is retained outside _forward, so latent preservation and output "
        "masking remain active. Audio timestep/mask handling is unchanged."
    )

    def apply(self, model):
        diffusion_model = getattr(getattr(model, "model", None), "diffusion_model", None)
        if not isinstance(diffusion_model, h3_model.MiniMaxH3Model):
            raise TypeError(
                "H3 Timestep Aligner expects a MiniMax H3 MODEL. "
                f"Received {type(diffusion_model).__name__}."
            )

        _install_timestep_aligner()
        patched = model.clone()
        transformer_options = patched.model_options.setdefault(
            "transformer_options", {}
        ).copy()
        transformer_options[_ALIGNER_OPTION] = True
        patched.model_options["transformer_options"] = transformer_options
        return (patched,)
