import pandas as pd

from churnlab.features import build_preprocessor, make_model_frame


def tiny_raw_frame():
    return pd.DataFrame(
        {
            "customerID": ["A", "B", "C", "D"],
            "gender": ["Female", "Male", "Female", "Male"],
            "SeniorCitizen": [0, 1, 0, 0],
            "Partner": ["Yes", "No", "No", "Yes"],
            "Dependents": ["No", "No", "Yes", "Yes"],
            "tenure": [1, 20, 40, 60],
            "PhoneService": ["Yes"] * 4,
            "MultipleLines": ["No", "Yes", "No", "Yes"],
            "InternetService": ["DSL", "Fiber optic", "DSL", "No"],
            "OnlineSecurity": ["No", "Yes", "No", "No internet service"],
            "OnlineBackup": ["No", "Yes", "No", "No internet service"],
            "DeviceProtection": ["No", "Yes", "No", "No internet service"],
            "TechSupport": ["No", "Yes", "No", "No internet service"],
            "StreamingTV": ["No", "Yes", "No", "No internet service"],
            "StreamingMovies": ["No", "Yes", "No", "No internet service"],
            "Contract": ["Month-to-month", "One year", "Two year", "Two year"],
            "PaperlessBilling": ["Yes", "Yes", "No", "No"],
            "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
            "MonthlyCharges": [50.0, 80.0, 40.0, 30.0],
            "TotalCharges": ["50", "1600", "1600", "1800"],
            "Churn": ["Yes", "No", "No", "No"],
        }
    )


def test_target_is_encoded_and_id_is_excluded():
    X, y = make_model_frame(tiny_raw_frame())
    assert y.tolist() == [1, 0, 0, 0]
    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert X["TotalCharges"].dtype.kind in "fi"


def test_preprocessor_handles_missing_numeric_and_unseen_categories():
    X, _ = make_model_frame(tiny_raw_frame())
    X.loc[0, "TotalCharges"] = float("nan")
    preprocessor = build_preprocessor(list(X.columns))
    transformed = preprocessor.fit_transform(X.iloc[1:])
    assert transformed.shape[0] == 3
    assert transformed.shape[1] > len(X.columns)
    assert preprocessor.transform(X.iloc[[0]]).shape[0] == 1
