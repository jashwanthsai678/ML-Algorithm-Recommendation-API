from fastapi import APIRouter, UploadFile, File, HTTPException
import pandas as pd

from app.services.dataset_analyzer import DatasetAnalyzer
from app.services.algorithm_recommender import AlgorithmRecommender
from app.services.ml_advisor import MLAdvisor
from app.models.response_models import MLAdviceResponse, DatasetSummary
from app.services.baseline_trainer import BaselineTrainer

router = APIRouter()
trainer = BaselineTrainer()

@router.post(
    "/analyze-dataset",
    response_model=MLAdviceResponse
)
async def analyze_dataset(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    df = pd.read_csv(file.file)

    analyzer = DatasetAnalyzer(df)
    recommender = AlgorithmRecommender()
    advisor = MLAdvisor()

    target_column = analyzer.detect_target_column()
    problem_type = analyzer.detect_problem_type(target_column)

    missing_info = analyzer.analyze_missing_values()
    feature_types = analyzer.analyze_feature_types(target_column)
    imbalance = analyzer.analyze_class_imbalance(target_column)

    recommendations = recommender.recommend(
        problem_type=problem_type,
        num_features=len(feature_types["numerical_features"]) + len(feature_types["categorical_features"]),
        num_samples=df.shape[0],
        has_categorical=len(feature_types["categorical_features"]) > 0,
        is_imbalanced=imbalance["is_imbalanced"] if imbalance else False
    )

    metrics = advisor.suggest_metrics(
        problem_type,
        imbalance["is_imbalanced"] if imbalance else False
    )

    preprocessing = advisor.suggest_preprocessing(
        has_missing=missing_info["has_missing"],
        has_categorical=len(feature_types["categorical_features"]) > 0
    )
    
    baseline_results = trainer.train(
    df=df,
    target_column=target_column,
    problem_type=problem_type
    )


    return {
        "dataset_summary": DatasetSummary(
            rows=df.shape[0],
            columns=df.shape[1],
            problem_type=problem_type,
            target_column=target_column
        ),
        "recommended_algorithms": recommendations,
        "suggested_metrics": metrics,
        "preprocessing_steps": preprocessing,
        "class_imbalance": imbalance,
        "baseline_results": baseline_results
    }
