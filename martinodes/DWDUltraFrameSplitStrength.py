import torch
import folder_paths
import comfy.utils
import comfy.sd

from .latentops import unpack_samples


def _dwd_runtime():
    # ComfyUI loads each custom-node folder as a package with a generated name.
    # Resolve the already-imported upstream runtime by suffix instead of assuming
    # its folder/package name.
    import importlib
    import sys

    adapter_module_name = next(
        (
            name for name in sys.modules
            if name.endswith(".dwd_runtime.adapter_patch")
            or name == "dwd_runtime.adapter_patch"
        ),
        None,
    )
    if adapter_module_name is None:
        raise RuntimeError(
            "DWD UltraFrame Split Strength Loader requires ComfyUI-DWD-UltraFrame "
            "to be installed and loaded before Martinodes."
        )
    package_prefix = adapter_module_name[:-len(".adapter_patch")]
    patch = importlib.import_module(adapter_module_name)
    head = importlib.import_module(package_prefix + ".dwd_head")
    return {
        "get_dwd_pixels": head.get_dwd_pixels,
        "ADAPTER_KEY_RULES": patch.ADAPTER_KEY_RULES,
        "DWD_HEAD_PATCHES": patch.DWD_HEAD_PATCHES,
        "install_minimax_h3_lora_keys_hook": patch.install_minimax_h3_lora_keys_hook,
        "load_adapter_module": patch.load_adapter_module,
        "split_adapter_state_dict": patch.split_adapter_state_dict,
        "convert_diffusers_to_comfyui": patch.convert_diffusers_to_comfyui,
        "_quantization_layer_from_key": patch._quantization_layer_from_key,
        "_mapped_weight_key": patch._mapped_weight_key,
    }


class DWDUltraFrameSplitStrengthLoader:
    """Load DWD UltraFrame with independent strengths for LoRA and full transformer weights."""

    @classmethod
    def INPUT_TYPES(cls):
        adapters = list(folder_paths.get_filename_list("loras") or [])
        preferred = "DWD_Ultraframe.safetensors"
        if preferred not in adapters:
            adapters.insert(0, preferred)
        default = preferred if preferred in adapters else adapters[0]
        return {
            "required": {
                "model": ("MODEL",),
                "adapter_name": (adapters, {"default": default}),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "full_weights_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "shift_video": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 20.0, "step": 0.5}),
                "shift_audio": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 12.0, "step": 0.5}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "Martinodes/DWD"
    DESCRIPTION = (
        "DWD UltraFrame loader with separate LoRA and full transformer-weight strengths. "
        "The DWD pixel head remains fully enabled; use the companion blend decoder to "
        "control the DWD-vs-VAE image contribution."
    )

    def load(
        self,
        model,
        adapter_name,
        lora_strength=1.0,
        full_weights_strength=1.0,
        shift_video=12.0,
        shift_audio=6.0,
    ):
        rt = _dwd_runtime()
        image_model = model.model.model_config.unet_config.get("image_model")
        if image_model not in rt["ADAPTER_KEY_RULES"]:
            raise ValueError(
                f"DWD UltraFrame requires a MiniMax H3 base model (got {image_model!r})."
            )

        adapter_path = folder_paths.get_full_path("loras", adapter_name)
        if not adapter_path:
            raise FileNotFoundError(
                f"Adapter {adapter_name!r} was not found in ComfyUI/models/loras."
            )
        adapter_sd = comfy.utils.load_torch_file(adapter_path, safe_load=True)

        # Separate the DWD output head from the transformer adapter tensors.
        for key in [k for k in list(adapter_sd) if k.startswith("dwd_deseam3d.")]:
            adapter_sd.pop(key)
        dwd_sd = {k: adapter_sd.pop(k) for k in list(adapter_sd) if k.startswith("dwd_")}

        key_mapping = rt["ADAPTER_KEY_RULES"][image_model](
            model.model.model_config.unet_config
        )
        full_sd, lora_sd = rt["split_adapter_state_dict"](
            adapter_sd, image_model
        )

        diffusion_model = model.model.diffusion_model
        sd = {}
        for key, value in full_sd.items():
            if key in key_mapping:
                rt["convert_diffusers_to_comfyui"](sd, value, key_mapping[key])
            else:
                layer, postfix = rt["_quantization_layer_from_key"](key)
                if postfix is not None:
                    key = (
                        rt["_mapped_weight_key"](key_mapping, layer + ".weight")[:-6]
                        + postfix
                    )
                sd[key] = value

        model_sd = diffusion_model.state_dict()

        def in_model(key):
            layer, postfix = rt["_quantization_layer_from_key"](key)
            return (key if postfix is None else layer + ".weight") in model_sd

        ignored = [k for k in sd if not in_model(k)]
        if ignored:
            import logging
            logging.warning("DWD UltraFrame: adapter tensors not in model, ignored: %s", ignored)
        sd = {k: v for k, v in sd.items() if in_model(k)}

        # Match the upstream loader's INT8 ConvRot handling: materialize the
        # adapter's quantized linear as a regular dequantized weight first.
        for layer in {k[:-len(".comfy_quant")] for k in sd if k.endswith(".comfy_quant")}:
            old = comfy.utils.get_attr(diffusion_model, layer)
            linear = comfy.ops.mixed_precision_ops().Linear(
                old.in_features, old.out_features, bias=False, device="cpu"
            )
            rt["load_adapter_module"](
                linear,
                {
                    k[len(layer) + 1:]: sd.pop(k)
                    for k in list(sd)
                    if k.rpartition(".")[0] == layer and k.rpartition(".")[2] != "bias"
                },
            )
            sd[layer + ".weight"] = linear.weight.dequantize()

        full_strength = float(full_weights_strength)
        blended_sd = {}
        for key, value in sd.items():
            base = model_sd[key]
            if (
                full_strength != 1.0
                and key.rsplit(".", 1)[-1] in ("weight", "bias")
                and torch.is_floating_point(value)
                and torch.is_floating_point(base)
            ):
                value = torch.lerp(
                    base.detach().to(device=value.device, dtype=torch.float32),
                    value.to(dtype=torch.float32),
                    full_strength,
                ).to(dtype=base.dtype)
            blended_sd[key] = value

        for key, value in blended_sd.items():
            if value.shape != model_sd[key].shape:
                raise ValueError(
                    f"Adapter tensor {key} has shape {tuple(value.shape)}, "
                    f"expected {tuple(model_sd[key].shape)}."
                )

        rt["install_minimax_h3_lora_keys_hook"]()
        patched = model.clone()
        for key in blended_sd:
            patched.patches.pop("diffusion_model." + key, None)
        if blended_sd:
            patched.add_patches(
                {
                    "diffusion_model." + key: ("set", (value,))
                    for key, value in blended_sd.items()
                },
                1.0,
            )

        if lora_sd:
            patched, _ = comfy.sd.load_lora_for_models(
                patched, None, lora_sd, float(lora_strength), 0
            )

        if dwd_sd:
            if image_model not in rt["DWD_HEAD_PATCHES"]:
                raise ValueError(
                    f"DWD pixel heads are not supported on {image_model} models."
                )
            patched = rt["DWD_HEAD_PATCHES"][image_model](
                patched, dwd_sd, rt["load_adapter_module"]
            )

        # Keep the native H3 sigma-shift behavior of the upstream loader.
        try:
            from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift
            patched = MiniMaxH3SigmaShift.execute(
                model=patched,
                shift_video=float(shift_video),
                shift_audio=float(shift_audio),
            )[0]
        except Exception:
            patched = patched.clone()
            patched.model_options.setdefault("transformer_options", {})
            patched.model_options["transformer_options"][
                "minimax_h3_sigma_shift_video"
            ] = float(shift_video)
            patched.model_options["transformer_options"][
                "minimax_h3_sigma_shift_audio"
            ] = float(shift_audio)

        return (patched,)


class DWDUltraFrameBlendDecode:
    """Blend the DWD pixel-head result with a normal H3 VAE decode."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "dwd_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "decode"
    CATEGORY = "Martinodes/DWD"
    DESCRIPTION = (
        "Decode the latent with the supplied VAE and blend the stored DWD pixel-head "
        "image over it. 0 = VAE, 1 = DWD, values above 1 extrapolate the DWD contribution."
    )

    def decode(self, samples, vae, dwd_strength=1.0):
        rt = _dwd_runtime()
        if samples is None or "samples" not in samples:
            raise ValueError("DWD blend decode: input LATENT has no 'samples'.")

        tensors = unpack_samples(samples["samples"])
        if not tensors:
            raise ValueError("DWD blend decode: no latent tensors found.")
        video_latent = tensors[0]
        vae_images = vae.decode(video_latent)
        dwd_images = rt["get_dwd_pixels"](samples).to(
            device=vae_images.device, dtype=vae_images.dtype
        )

        # DWD runtime returns [F,H,W,C]; native VAE decode usually returns
        # [B,F,H,W,C]. Remove/add a singleton batch dimension as needed.
        if dwd_images.ndim == 4 and vae_images.ndim == 5 and vae_images.shape[0] == 1:
            dwd_images = dwd_images.unsqueeze(0)
        elif dwd_images.ndim == 5 and vae_images.ndim == 4 and dwd_images.shape[0] == 1:
            dwd_images = dwd_images[0]

        if tuple(dwd_images.shape) != tuple(vae_images.shape):
            raise ValueError(
                "DWD/VAE decoded image shapes differ: "
                f"DWD={tuple(dwd_images.shape)}, VAE={tuple(vae_images.shape)}. "
                "The blend requires identical frame count and resolution."
            )

        strength = float(dwd_strength)
        images = vae_images + (dwd_images - vae_images) * strength
        return (images.clamp(0.0, 1.0),)
