"""ComfyUI custom nodes for ACE-Music-V1-Flash-Studio (`SpecEncoder-4096`, `SpecDecoder-4096`, & `SpecRefiner-4096`)."""

try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except ImportError:
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
