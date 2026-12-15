"""GP import for the shared EmbracePlus AVRO reader."""
import sys
from dare_wearables.wrist.data_io import read_avro_mod as _implementation

sys.modules[__name__] = _implementation
