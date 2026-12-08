from __future__ import annotations
import pandas as pd
from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput
FEATURES = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]

def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    """Считает корреляции Пирсона признаков с MRI_Count отдельно по полу."""
    df = pd.read_csv(data.csv_path, sep="\t", na_values=["NA", "N/A", ""])
    required = {"Gender", "MRI_Count", *FEATURES}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"В таблице отсутствуют обязательные столбцы: {sorted(missing)}")
    df["Gender"] = df["Gender"].astype("string").str.strip().str.lower()
    women = df[df["Gender"].isin(["female", "f", "woman", "жен"])]
    men = df[df["Gender"].isin(["male", "m", "man", "муж"])]
    def correlations(group):
        result = {}
        for feature in FEATURES:
            value = group[feature].corr(group["MRI_Count"], method="pearson")
            result[feature] = float(value) if pd.notna(value) else float("nan")
        return result
    women_corr, men_corr = correlations(women), correlations(men)
    candidates = [(f, v) for d in (women_corr, men_corr) for f, v in d.items() if pd.notna(v)]
    if not candidates:
        raise ValueError("Невозможно вычислить корреляции: недостаточно непустых данных.")
    strongest = max(candidates, key=lambda item: abs(item[1]))[0]
    return BrainCorrelationSummary(men_count=int(len(men)), women_count=int(len(women)),
        women_mri_correlation=women_corr, men_mri_correlation=men_corr,
        strongest_mri_feature=strongest)
