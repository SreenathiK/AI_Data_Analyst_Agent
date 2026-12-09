
import pandas as pd
from langchain.tools import tool
from tools.serialization import make_json_safe


def create_report_tool(df: pd.DataFrame):

    @tool
    def generate_report() -> dict:
        """
        Generate a comprehensive analytical report
        about the uploaded dataset.

        Includes dataset overview, numerical summaries,
        categorical summaries, missing values and
        data quality observations.

        Use this tool when the user requests a complete
        report or overall analysis of the dataset.
        """

        # 1. Check for an empty dataset
        if df.empty:
            return {
                "error": "Cannot generate a report because the dataset is empty."
            }

        # 2. Dataset overview
        overview = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "column_names": df.columns.tolist(),
            "duplicate_rows": int(df.duplicated().sum())
        }

        # 3. Missing value summary
        missing_values = {}

        for column in df.columns:

            missing_count = int(df[column].isnull().sum())

            missing_percentage = (
                (missing_count / len(df)) * 100
            )

            missing_values[column] = {
                "missing_count": missing_count,
                "missing_percentage": round(
                    missing_percentage, 2
                )
            }

        # 4. Numerical column summaries
        numerical_summary = {}

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns

        for column in numeric_columns:

            values = df[column].dropna()

            if values.empty:

                numerical_summary[column] = {
                    "valid_values": 0,
                    "mean": None,
                    "median": None,
                    "minimum": None,
                    "maximum": None,
                    "standard_deviation": None,
                    "warning": "No valid numerical values available."
                }

                continue

            numerical_summary[column] = {
                "valid_values": int(values.count()),
                "mean": values.mean(),
                "median": values.median(),
                "minimum": values.min(),
                "maximum": values.max(),
                "standard_deviation": (
                    values.std()
                    if values.count() >= 2
                    else None
                ),
                "warning": (
                    None
                    if values.count() >= 2
                    else "Standard deviation requires at least two valid values."
                )
            }

        # 5. Categorical column summaries
        categorical_summary = {}

        categorical_columns = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns

        for column in categorical_columns:

            categorical_summary[column] = {
                "unique_values": int(df[column].nunique()),
                "top_values": (
                    df[column]
                    .value_counts()
                    .head(5)
                    .to_dict()
                )
            }

        # 6. Combine all results
        result = {
            "dataset_overview": overview,
            "missing_values": missing_values,
            "numerical_summary": numerical_summary,
            "categorical_summary": categorical_summary
        }

        return make_json_safe(result)

    return generate_report
