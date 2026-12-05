import pandas as pd
import pytest

from churnlab.config import EXPECTED_COLUMNS
from churnlab.data import validate_raw_frame


def test_raw_data_contract_rejects_missing_columns():
    frame = pd.DataFrame({"Churn": ["Yes"]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_raw_frame(frame)


def test_raw_data_contract_accepts_expected_columns():
    row = {column: "x" for column in EXPECTED_COLUMNS}
    row["Churn"] = "No"
    frame = pd.DataFrame([row])
    validate_raw_frame(frame)
