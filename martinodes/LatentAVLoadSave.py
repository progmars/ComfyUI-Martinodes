import os
import torch
import safetensors.torch
import folder_paths
import comfy.nested_tensor
from .latentops import unpack_samples
from .shared import CATEGORY

class NonePlugger:

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {}}

    RETURN_TYPES = ("*", )
    RETURN_NAMES = ("any", )
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self):
        return (None, )


class SaveAVLatent:

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "av_latent": ("LATENT", ),
            "filename_prefix": ("STRING", {"default": "av_latents/latent"}),
            "video_filename_prefix": ("STRING", {"default": "video"})
        }}

    RETURN_TYPES = ("STRING", )
    RETURN_NAMES = ("video_sync_latent_filename_prefix", )
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(self, av_latent, filename_prefix, video_filename_prefix):
        output_dir = folder_paths.get_output_directory()

        # Leverage ComfyUI API for standard subfolder, filename, and incrementing counter logic
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, output_dir
        )

        output_filename = f"{filename}_{counter:05d}.avlatent"
        output_path = os.path.join(full_output_folder, output_filename)

        output_dict = {}
        
        samples = av_latent.get("samples")
        tensors = unpack_samples(samples)

        output_dict["tensor_count"] = torch.tensor([len(tensors)], dtype=torch.int32)
        for i, t in enumerate(tensors):
            output_dict[f"latent_{i}"] = t.detach().contiguous()

        dwd_pixels = av_latent.get("dwd_pixels")

        if dwd_pixels is not None:
            # DWD pixels are normalized to [-1, 1]. Quantize to uint8 for storage.
            dwd_pixels_u8 = (
                (dwd_pixels.detach().float().clamp(-1.0, 1.0) + 1.0) * 127.5
            ).round().to(dtype=torch.uint8, device="cpu").contiguous()

            output_dict["dwd_pixels"] = dwd_pixels_u8
            print(
                f"[AVLatent] Saved DWD pixels as uint8: "
                f"{tuple(dwd_pixels_u8.shape)}"
            )

        # Save purely as safetensors with no metadata
        safetensors.torch.save_file(output_dict, output_path)

        video_sync_latent_filename_prefix = ""
        if video_filename_prefix:
            video_sync_latent_filename_prefix = f"{video_filename_prefix}_ltnt_{counter:05d}"

        return (video_sync_latent_filename_prefix, )


class LoadAVLatent:

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "file_select": (s.get_saved_latents(), )
            },
            "optional": {
                "file_path": ("STRING", )
            }
        }

    RETURN_TYPES = ("LATENT", )
    RETURN_NAMES = ("av_latent", )
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, file_select, file_path: None):

        # manual file path overrides selector (useful for automation from other nodes)
        if not file_path:
            file_path = file_select
        
        if not file_path:
            return (None, )

        # Reconstruct path relative to the output directory
        target_path = os.path.join(folder_paths.get_output_directory(), file_path)
        
        # Fallback to absolute path
        if not os.path.exists(target_path) and os.path.isabs(file_path):
            target_path = file_path

        if not os.path.exists(target_path):
            print(f"LoadAVLatent: File not found at '{target_path}'. Passing None.")
            return (None, )

        try:
            with open(target_path, "rb") as latent_file:
                file_data = latent_file.read()
            data = safetensors.torch.load(file_data)
            av_latent = {}

            # Reconstruct main samples sequence
            if "tensor_count" in data:
                count = int(data["tensor_count"].item())
                tensors = [data[f"latent_{i}"].float() for i in range(count)]

                av_latent["samples"] = (
                    tensors[0]
                    if count == 1
                    else comfy.nested_tensor.NestedTensor(tensors)
                )

            # Restore uint8 DWD pixels to float16 for the in-memory LATENT.
            if "dwd_pixels" in data:
                pixels = (
                    data["dwd_pixels"].to(device="cpu", dtype=torch.float16)
                    .div_(127.5)
                    .sub_(1.0)
                    .contiguous()
                )

                av_latent["dwd_pixels"] = pixels

            return (av_latent, )

        except Exception as e:
            print(f"LoadAVLatent: Failed to load safetensors {file_path}. Passing None. Error: {e}")
            return (None, )


    @staticmethod
    def get_saved_latents():
        output_dir = folder_paths.get_output_directory()
        files = []

        if not os.path.exists(output_dir):
            return []

        # Recursively scan the output directory for avlatents
        for root, _, filenames in os.walk(output_dir):
            for f in filenames:
                if f.endswith(".avlatent"):
                    full_path = os.path.join(root, f)
                    # Store paths relative to the output directory
                    rel_path = os.path.relpath(full_path, output_dir)
                    # Normalize slashes for ComfyUI cross-platform consistency
                    files.append((rel_path.replace("\\", "/"), os.path.getmtime(full_path)))

        # Newest first
        files.sort(key=lambda item: item[1], reverse=True)

        return [f for f, _ in files]

