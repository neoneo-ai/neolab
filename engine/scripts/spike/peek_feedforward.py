"""看 diffusers FeedForward 的 swiglu 子层布局（fc1/fc2 映射依据）。"""
import inspect
import sys

from diffusers.models.attention import FeedForward, SwiGLU

print(inspect.getsource(SwiGLU.__init__))
print(inspect.getsource(SwiGLU.forward))
sys.exit(0)
