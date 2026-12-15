"""GP import for the shared EmbracePlus AVRO-to-Parquet conversion."""
import sys
from dare_wearables.wrist.data_io import empatica as _implementation

sys.modules[__name__] = _implementation
