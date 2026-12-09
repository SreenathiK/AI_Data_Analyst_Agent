
import pandas as pd
from langchain.tools import tool
from tools.serialization import make_json_safe


def create_inspect_data_tool(df: pd.DataFrame):

    @tool
    def inspect_data() -> dict:
        """
        Inspect the uploaded dataset.

        Returns:
        - Total rows and columns
        - Column names and data types
        - Missing value counts and percentages
        - Numerical, categorical and datetime columns
        - Duplicate row count
        - First five sample records

        Use this tool when the user asks about the
        dataset structure, contents or general overview.
        """

        total_rows = len(df)

        numerical_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        datetime_columns = df.select_dtypes(
            include=["datetime"]
        ).columns.tolist()

        missing_counts = df.isnull().sum()

        if total_rows > 0:
            missing_percentages = (
                (missing_counts / total_rows) * 100
            ).round(2).to_dict()
        else:
            missing_percentages = {
                column: 0.0 for column in df.columns
            }

        result = {

            "total_rows": total_rows,

            "total_columns": len(df.columns),

            "column_names": df.columns.tolist(),

            "data_types": df.dtypes.astype(str).to_dict(),

            "numerical_columns": numerical_columns,

            "categorical_columns": categorical_columns,

            "datetime_columns": datetime_columns,

            "missing_values": missing_counts.to_dict(),

            "missing_percentages": missing_percentages,

            "duplicate_rows": int(df.duplicated().sum()),

            "dataset_is_empty": df.empty,

            "warnings": (
            ["The uploaded dataset contains no records."]
                if df.empty
                else []
            ),
            
            "sample_records": df.head(5).to_dict(
                orient="records"
            )
        }

        return make_json_safe(result)

    return inspect_data
