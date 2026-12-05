from dataclasses import dataclass

import numpy as np


@dataclass
class RasterValue:
    data: np.ma.MaskedArray
    transform: object
    crs: object
    bands: list[str]
