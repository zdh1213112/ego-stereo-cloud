# FFS inference code

The model checkpoint refers to the original Python module names `core` and `Utils`.
Keep this subtree on the import path via `ego_stereo/__init__.py`.

This subset comes from the local Fast-FoundationStereoPose checkout. The compatibility
module `Utils.py` exposes only the inference precision constant. In `core/distill_block.py`
the attention layer uses its direct module name. In `core/geometry.py` autocast uses
the current PyTorch API. See [LICENSE.txt](LICENSE.txt).
