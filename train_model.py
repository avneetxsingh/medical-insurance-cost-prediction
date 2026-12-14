"""Export the enhanced regression from insurance_analysis.ipynb."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from feature_engineering import add_features

ROOT = Path(__file__).resolve().parent


SOURCE = (
    "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/"
    "ff933238d9c30da179b7e3ad4b6ca938d67efc53/insurance.csv"
)


def train():
    local = ROOT / "data" / "insurance 3.csv"
    data = pd.read_csv(local if local.exists() else SOURCE).drop_duplicates()
    data["smoker"] = data["smoker"].map({"yes": 1, "no": 0})
    charges = data.pop("charges")
    train_x, test_x, train_y, test_y = train_test_split(
        data, charges, test_size=0.2, random_state=42
    )
    baseline = make_pipeline(
        ColumnTransformer([
            ("num", "passthrough", ["age", "bmi", "children", "smoker"]),
            ("cat", OneHotEncoder(drop="first"), ["sex", "region"]),
        ]),
        LinearRegression(),
    )
    baseline.fit(train_x, train_y)
    baseline_pred = baseline.predict(test_x)

    # The notebook includes smoking through the BMI interaction only.
    preprocess = ColumnTransformer([
        ("num", "passthrough", ["age", "bmi", "children", "age_squared", "bmi_smoker"]),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), ["sex", "region"]),
    ])
    model = make_pipeline(FunctionTransformer(add_features), preprocess, LinearRegression())
    model.fit(train_x, train_y)
    predicted = model.predict(test_x)
    stats = dict(
        n=len(data), test_n=len(test_x), median=charges.median(), mean=charges.mean(),
        mae=mean_absolute_error(test_y, predicted), r2=r2_score(test_y, predicted),
        rmse=root_mean_squared_error(test_y, predicted),
    )
    for label, values in [("Baseline", baseline_pred), ("Enhanced", predicted)]:
        print(f"{label:10}  MAE ${mean_absolute_error(test_y, values):,.2f}  "
              f"RMSE ${root_mean_squared_error(test_y, values):,.2f}  "
              f"R2 {r2_score(test_y, values):.4f}")
    residuals = test_y - predicted
    print(f"Median absolute error: ${residuals.abs().median():,.2f}")
    print(f"Errors over $10,000: {(residuals.abs() > 10000).sum()} "
          f"({(residuals > 10000).sum()} underestimates)")
    return model, stats


if __name__ == "__main__":
    model, stats = train()
    output = ROOT / "models" / "enhanced.joblib"
    output.parent.mkdir(exist_ok=True)
    joblib.dump((model, stats), output)
