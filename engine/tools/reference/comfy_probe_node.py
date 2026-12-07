"""Temporary probe node: save AV nested latent parts as .pt for offline analysis.

Test scaffolding only (lives in the ComfyUI install, not in neo-engine-lab).
"""

import os

import folder_paths
import torch


class NeoSaveLatentPT:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",),
                             "name": ("STRING", {"default": "neo_lat"})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "neo"

    def save(self, samples, name="neo_lat"):
        out_dir = folder_paths.get_output_directory()
        t = samples["samples"]
        parts = t.unbind() if getattr(t, "is_nested", False) else [t]
        path = os.path.join(out_dir, name + ".pt")
        torch.save({f"part{i}": p.cpu() for i, p in enumerate(parts)}, path)
        return {"ui": {"text": [path]}}


NODE_CLASS_MAPPINGS = {"NeoSaveLatentPT": NeoSaveLatentPT}
NODE_DISPLAY_NAME_MAPPINGS = {"NeoSaveLatentPT": "Neo Save Latent PT"}
