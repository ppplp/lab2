from __future__ import annotations
import pandas as pd
from grader_contracts.pandas_tasks import TitanicInput, TitanicSummary

def analyze_titanic(data: TitanicInput) -> TitanicSummary:
    df = pd.read_csv(data.csv_path)
    required = {"Age", "Pclass", "Survived", "Fare"}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"В CSV отсутствуют обязательные столбцы: {sorted(missing_columns)}")
    missing_by_column = {str(c): int(n) for c, n in df.isna().sum().items()}
    adults_over_30_count = int((df["Age"] > 30).sum())
    mean_age = df.groupby("Pclass", dropna=True)["Age"].mean()
    survival_rate = df.groupby("Pclass", dropna=True)["Survived"].mean()
    mean_age_by_pclass = {int(k): float(v) for k, v in mean_age.items() if pd.notna(v)}
    survival_rate_by_pclass = {int(k): float(v) for k, v in survival_rate.items() if pd.notna(v)}
    highest_fares = [float(v) for v in df["Fare"].dropna().nlargest(5).tolist()]
    return TitanicSummary(row_count=int(len(df)), missing_by_column=missing_by_column,
        adults_over_30_count=adults_over_30_count, mean_age_by_pclass=mean_age_by_pclass,
        survival_rate_by_pclass=survival_rate_by_pclass, highest_fares=highest_fares)
