import pyarrow as pa
import torch
import logging
import math
from typing import Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

class DataValidator:
    """
    Checks the generated Arrow files for corruption, NaNs, or shape mismatches.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.expected_shape = self.config.get("expected_shape") # e.g. (-1, 86, 3)
        self.allow_nans = self.config.get("allow_nans", False)

    def validate(self, arrow_path: str) -> bool:
        """
        Iterate through the Arrow file and check constraints.
        """
        try:
            source = pa.memory_map(arrow_path)
            table = pa.ipc.open_file(source).read_all()
            
            logger.info(f"Validating {arrow_path}. Rows: {len(table)}")
            
            for i in range(len(table)):
                row = table.slice(i, 1).to_pydict()
                
                # 1. NaN check
                if not self.allow_nans:
                    kp_data = row.get("keypoints", [[]])[0]
                    # Check for None, NaN (float) or NaN (tensor)
                    for val in kp_data:
                        if val is None:
                            logger.error(f"Row {i} contains None value.")
                            return False
                        if isinstance(val, float) and math.isnan(val):
                            logger.error(f"Row {i} contains NaN float.")
                            return False
                        if torch.is_tensor(val) and torch.isnan(val).any():
                            logger.error(f"Row {i} contains NaN tensor.")
                            return False
                
                # 2. Shape check
                if self.expected_shape and "shape" in row:
                    actual_shape = row["shape"][0]
                    for dim_idx, expected_dim in enumerate(self.expected_shape):
                        if expected_dim != -1 and actual_shape[dim_idx] != expected_dim:
                            logger.error(f"Row {i} shape mismatch. Expected {self.expected_shape}, got {actual_shape}")
                            return False
            
            source.close()
            logger.info("Validation successful.")
            return True
            
        except Exception as e:
            logger.error(f"Validation failed with error: {e}")
            return False
