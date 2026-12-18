from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUM_COLS = ["SeniorCitizen"]
SERVICE_COLS = [
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

def load_and_clean_data(csv_path: str| Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["customerID"])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    for col in SERVICE_COLS:
        df[col] = df[col].replace({
            "No internet service": "No",
            "No phone service" : "No"
        })
    df["Churn"] = df["Churn"].map({"Yes":1, "No":0})
    return df

def split_data(
        df: pd.DataFrame,
        test_size: float=0.20,
        random_state: int=42
):
    x = df.drop(columns=["Churn"])
    y=df["Churn"]

    return train_test_split(
        x,y,test_size=test_size, random_state=random_state, stratify=y
    )

def build_preprocessor(x_sample: pd.DataFrame) -> ColumnTransformer:
    cat_cols = x_sample.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("bin", "passthrough", BINARY_NUM_COLS),
            ("cats", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
            
        ]
    )

def save_preprocessor(preprocessor: ColumnTransformer,output_path:str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)

def load_preprocessor(path: str | Path) -> ColumnTransformer:
    return joblib.load(path)

if __name__ == "__main__":
    df_clean = load_and_clean_data("data/archive/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    x_train, x_test, y_train, y_test = split_data(df_clean)

    preprocessor = build_preprocessor(x_train)
    preprocessor.fit(x_train)

    save_preprocessor(preprocessor, "models/preprocessor.joblib")
    print(f"Train shape: {x_train.shape} | Test shape: {x_test.shape}")
    print("Saved fitted preprocessor to models/preprocessor.joblib")
