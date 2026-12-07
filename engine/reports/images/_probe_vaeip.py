"""探针：安装版 VaeImageProcessor 的 RGBA preprocess 口径（resample / 归一通道 / 4 通道行为）。"""
import inspect

from diffusers.image_processor import VaeImageProcessor

vp = VaeImageProcessor()
c = vp.config
print("config:", {k: getattr(c, k, None) for k in c.keys()})
src = inspect.getsource(VaeImageProcessor.preprocess)
i = src.index("if isinstance(image, list) and isinstance(image[0], torch.Tensor)")
j = src.index("channel = image.shape[1]")
print("=== full preprocess ===")
print(src)
print("=== normalize ===")
print(inspect.getsource(VaeImageProcessor.normalize))
print("=== pil_to_numpy ===")
print(inspect.getsource(VaeImageProcessor.pil_to_numpy))
print("=== numpy_to_pt ===")
print(inspect.getsource(VaeImageProcessor.numpy_to_pt))
print("=== convert_to_rgb ===")
print(inspect.getsource(VaeImageProcessor.convert_to_rgb))
print("=== get_default_height_width ===")
print(inspect.getsource(VaeImageProcessor.get_default_height_width))
