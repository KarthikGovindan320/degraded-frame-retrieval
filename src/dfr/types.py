from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

ImageArrayUInt8: TypeAlias = NDArray[np.uint8]
FloatArray: TypeAlias = NDArray[np.float32]
SeverityMap: TypeAlias = NDArray[np.float32]
ReliabilityWeights: TypeAlias = NDArray[np.float32]

__all__ = [
    "FloatArray",
    "ImageArrayUInt8",
    "ReliabilityWeights",
    "SeverityMap",
]
