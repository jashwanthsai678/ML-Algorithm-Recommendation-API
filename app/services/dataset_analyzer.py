import pandas as pd


class DatasetAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def detect_target_column(self):
        common_targets = [
            "target", "label", "class", "outcome", "y", "result"
        ]

        for col in self.df.columns:
            if col.lower() in common_targets:
                return col

        return self.df.columns[-1]

    def detect_problem_type(self, target_column: str):
        target_series = self.df[target_column]
        unique_values = target_series.nunique()

        if target_series.dtype == "object":
            return "classification"

        if unique_values <= 10:
            return "classification"

        return "regression"

    def analyze_missing_values(self):
        missing = self.df.isnull().sum()
        total_missing = missing.sum()

        return {
            "has_missing": total_missing > 0,
            "missing_per_column": missing[missing > 0].to_dict()
        }

    def analyze_feature_types(self, target_column: str):
        features = self.df.drop(columns=[target_column])

        numerical = features.select_dtypes(include=["int64", "float64"]).columns.tolist()
        categorical = features.select_dtypes(include=["object"]).columns.tolist()

        return {
            "numerical_features": numerical,
            "categorical_features": categorical
        }

    def analyze_class_imbalance(self, target_column: str):
        target_series = self.df[target_column]
        
        if self.detect_problem_type(target_column) != "classification":
            return None

        value_counts = target_series.value_counts(normalize=True)

        distribution = {
            str(k): float(v) for k, v in value_counts.items()
        }

        is_imbalanced = any(v < 0.2 for v in distribution.values())

        return {
            "class_distribution": distribution,
            "is_imbalanced": bool(is_imbalanced)
        }


