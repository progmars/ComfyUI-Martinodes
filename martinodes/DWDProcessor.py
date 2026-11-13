import sys

import torch

from .shared import CATEGORY


def find_dwd_namespace():
    """Find the loaded piFlow DWD module without invoking module __getattr__."""
    for module in tuple(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if namespace is not None and (
            callable(namespace.get("get_dwd_pixels"))
            and callable(namespace.get("latent_fingerprint"))
            and isinstance(namespace.get("DWD_PIXELS"), dict)
        ):
            return namespace
    return None


class DWDProcessor:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"av_latent": ("LATENT", )}}

    RETURN_TYPES = ("LATENT", )
    RETURN_NAMES = ("av_latent", )
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Synchronizes DWD pixels between the latent and the piFlow registry."

    def run(self, av_latent):
        dwd = find_dwd_namespace()
        if dwd is None:
            print("[DWDProcessor] piFlow DWD module not loaded; latent passed through unchanged.")
            return (av_latent, )

        pixels = av_latent.get("dwd_pixels")
        if pixels is None:
            try:
                pixels = dwd["get_dwd_pixels"](av_latent)
            except RuntimeError as e:
                if "No DWD pixels for this latent" not in str(e):
                    raise
                print("[DWDProcessor] No DWD pixels registered for this latent.")
                return (av_latent, )

            result = av_latent.copy()
            result["dwd_pixels"] = pixels.detach().to(
                dtype=torch.float16, device="cpu"
            ).contiguous()
            return (result, )

        samples = av_latent["samples"]
        video = samples.unbind()[0] if samples.is_nested else samples
        fingerprint = dwd["latent_fingerprint"](video)
        registry = dwd["DWD_PIXELS"]
        registry[fingerprint] = pixels.float()
        while len(registry) > dwd.get("MAX_DWD_PIXELS", 4):
            registry.popitem(last=False)
        print(f"[DWDProcessor] Registered DWD pixels for latent {fingerprint[:12]}")
        return (av_latent, )
