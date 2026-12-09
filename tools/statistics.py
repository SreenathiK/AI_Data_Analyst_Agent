
import pandas as pd
from langchain.tools import tool
from tools.serialization import make_json_safe


def create_statistics_tool(df: pd.DataFrame):

    @tool
    def calculate_statistics(
        column: str,
        filter_column: str = "",
        filter_values: list[str] = None,
        group_by: str = ""
    ) -> dict:
        """
        Calculate statistical measurements for a numeric
        column in the uploaded dataset.

        Returns mean, median, mode, minimum, maximum,
        sum, standard deviation and count.

        Optional filtering:
        Use filter_column and filter_values to select records.

        Optional grouping:
        Use group_by to calculate separate statistics
        for each group.

        Use this tool for numerical statistics and comparisons.
        """

        # 1. Check for an empty dataset
        if df.empty:
            return {
                "error": "Cannot calculate statistics because the dataset is empty."
            }

        # 2. Check whether the requested column exists
        if column not in df.columns:
            return {
                "error": f"Column '{column}' does not exist."
            }
        if df[column].notna().sum() == 0:
            return {
                "error": f"Column '{column}' has no valid values."
            }

        # 3. Check whether the column is numeric
        if not pd.api.types.is_numeric_dtype(df[column]):
            return {
                "error": f"Column '{column}' is not numeric."
            }

        working_df = df.copy()

        # 4. Validate and apply optional filtering
        if filter_values is not None:

            if not filter_column:
                return {
                    "error": "A filter column is required when filter values are provided."
                }

            if filter_column not in df.columns:
                return {
                    "error": f"Filter column '{filter_column}' does not exist."
                }

            if not filter_values:
                return {
                    "error": "At least one filter value must be provided."
                }

            selected_values = [
                str(value).casefold()
                for value in filter_values
            ]

            working_df = working_df[
                working_df[filter_column]
                .astype(str)
                .str.casefold()
                .isin(selected_values)
            ]

            if working_df.empty:
                return {
                    "error": "No records matched the selected filter values."
                }

        # 5. Validate optional grouping
        if group_by and group_by not in working_df.columns:
            return {
                "error": f"Group column '{group_by}' does not exist."
            }

        # 6. Helper function to calculate statistics
        def calculate_values(data):

            values = data[column].dropna()

            if values.empty:
                return {
                    "total_records": len(data),
                    "valid_values": 0,
                    "mean": None,
                    "median": None,
                    "mode": [],
                    "minimum": None,
                    "maximum": None,
                    "sum": None,
                    "standard_deviation": None,
                    "warning": "No valid numerical values available."
                }

            return {
                "total_records": len(data),
                "valid_values": int(values.count()),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "mode": values.mode().tolist(),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "sum": float(values.sum()),

                "standard_deviation": (
                    float(values.std())
                    if values.count() >= 2
                    else None
                ),

                "warning": (
                    None
                    if values.count() >= 2
                    else "Standard deviation requires at least two valid values."
                )
            }

        # 7. Calculate statistics separately for each group
        if group_by:

            groups = {}

            for group_name, group_df in working_df.groupby(
                group_by,
                dropna=False
            ):

                group_result = calculate_values(group_df)

                # Give missing group names a readable label
                display_name = (
                    "Missing values"
                    if pd.isna(group_name)
                    else str(group_name)
                )

                groups[display_name] = group_result

            result = {
                "column": column,
                "group_by": group_by,
                "groups": groups
            }

        # 8. Otherwise calculate overall statistics
        else:

            result = calculate_values(working_df)

            if result["valid_values"] == 0:
                return {
                    "error": f"Column '{column}' has no valid numerical values."
                }

            result["column"] = column

        result["filter_column"] = filter_column
        result["filter_values"] = filter_values

        return make_json_safe(result)

    return calculate_statistics
