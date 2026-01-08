import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score


class BaselineTrainer:

    def train(
        self,
        df: pd.DataFrame,
        target_column: str,
        problem_type: str
    ):
        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Keep only numeric features for baseline
        X = X.select_dtypes(include=["int64", "float64"])

        if X.empty:
            return {"error": "No numeric features available for baseline training"}

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        if problem_type == "classification":
            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            return {
                "model": "Logistic Regression",
                "accuracy": float(accuracy_score(y_test, preds)),
                "f1_score": float(f1_score(y_test, preds, average="weighted"))
            }

        else:
            model = LinearRegression()
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            return {
                "model": "Linear Regression",
                "rmse": float(mean_squared_error(y_test, preds, squared=False)),
                "r2_score": float(r2_score(y_test, preds))
            }
