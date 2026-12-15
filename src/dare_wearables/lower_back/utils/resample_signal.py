"""Compatibility import for the shared signal resampling implementation."""
import sys
from dare_wearables.common import resample_signal as _implementation

sys.modules[__name__] = _implementation
