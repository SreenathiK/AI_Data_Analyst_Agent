
import pandas as pd
from langchain.tools import tool
from tools.serialization import make_json_safe


def create_filter_tool(df: pd.DataFrame):

    @tool
    def filter_data(
        column: str,
        operator: str,
        value: str
    ) -> dict:
        """
        Filter the uploaded dataset using a column,
        comparison operator and value.

        Supported operators:
        equals, not_equals, greater_than, less_than,
        greater_equal, less_equal and contains.

        Use this tool when the user asks to find
        records matching specific conditions.
        """

        # 1. Check for an empty dataset
        if df.empty:
            return {
                "error": "Cannot filter because the dataset is empty."
            }

        # 2. Check whether column exists
        if column not in df.columns:
            return {
                "error": f"Column '{column}' does not exist."
            }

        # 3. Check whether operator is supported
        valid_operators = [
            "equals",
            "not_equals",
            "greater_than",
            "less_than",
            "greater_equal",
            "less_equal",
            "contains"
        ]

        if operator not in valid_operators:
            return {
                "error": f"Unsupported operator: {operator}"
            }

        # 4. Check whether value is empty
        if value is None or not str(value).strip():
            return {
                "error": "A filter value must be provided."
            }

        series = df[column]

        # 5. Perform filtering
        if operator == "equals":
            filtered_df = df[
                series.notna() &
                (series.astype(str).str.casefold() == value.casefold())
            ]

        elif operator == "not_equals":
            filtered_df = df[
                series.notna() &
                (series.astype(str).str.casefold() != value.casefold())
            ]

        elif operator == "contains":
            filtered_df = df[
                series.astype("string").str.contains(
                    value,
                    case=False,
                    na=False,
                    regex=False
                )
            ]

        else:

            # Numeric comparisons
            numeric_series = pd.to_numeric(
                series,
                errors="coerce"
            )

            try:
                numeric_value = float(value)
            except (ValueError, TypeError):
                return {
                    "error": "A numeric value is required for this operator."
                }

            if operator == "greater_than":
                filtered_df = df[numeric_series > numeric_value]

            elif operator == "less_than":
                filtered_df = df[numeric_series < numeric_value]

            elif operator == "greater_equal":
                filtered_df = df[numeric_series >= numeric_value]

            elif operator == "less_equal":
                filtered_df = df[numeric_series <= numeric_value]

        # 6. Return results
        result = {
            "total_matches": len(filtered_df),
            "records": filtered_df.head(50).to_dict(orient="records")
        }

        return make_json_safe(result)

    return filter_data
