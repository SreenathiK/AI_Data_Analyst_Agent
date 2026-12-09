
import json
import math
from datetime import date, datetime

import numpy as np
import pandas as pd


def make_json_safe(data):

    def normalize(value):

        # Handle missing values
        if value is None or value is pd.NA or value is pd.NaT:
            return None

        # Handle dictionaries
        if isinstance(value, dict):
            return {
                str(key): normalize(item)
                for key, item in value.items()
            }

        # Handle lists and tuples
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]

        # Handle NumPy arrays
        if isinstance(value, np.ndarray):
            return normalize(value.tolist())

        # Convert NumPy values into Python values
        if isinstance(value, np.generic):
            value = value.item()

        # Handle NaN and infinity
        if isinstance(value, float) and not math.isfinite(value):
            return None

        # Handle dates
        if isinstance(value, (pd.Timestamp, datetime, date)):
            return value.isoformat()

        return value

    normalized_data = normalize(data)

    # Convert the result into standard JSON-compatible Python objects
    return json.loads(
        json.dumps(
            normalized_data,
            allow_nan=False,
            default=str
        )
    )
