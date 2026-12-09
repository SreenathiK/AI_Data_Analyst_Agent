
import pandas as pd
from langchain.tools import tool
from tools.serialization import make_json_safe


def create_anomaly_tool(df: pd.DataFrame):

    @tool
    def detect_anomalies(
        column: str,
        group_by: str = "",
        group_values: list[str] | None = None
    ) -> dict:
        """
        Detect unusual values in a numeric dataset column
        using the Interquartile Range (IQR) method.

        By default, detects outliers across the entire dataset.

        Optional group_by:
        Calculate separate IQR boundaries for each group.

        Optional group_values:
        Restrict analysis to selected groups.

        Use this tool when the user asks to identify
        outliers or unusual numerical values.
        """

        # 1. Check for an empty dataset
        if df.empty:
            return {
                "error": "Cannot detect anomalies because the dataset is empty."
            }

        # 2. Check whether column exists
        if column not in df.columns:
            return {
                "error": f"Column '{column}' does not exist."
            }

        # 3. Check whether column contains valid values
        if df[column].notna().sum() == 0:
            return {
                "error": f"Column '{column}' has no valid values."
            }

        # 4. Check whether column is numeric
        if not pd.api.types.is_numeric_dtype(df[column]):
            return {
                "error": f"Column '{column}' is not numeric."
            }

        working_df = df.copy()

        # 5. Validate optional grouping
        if group_by:

            if group_by not in df.columns:
                return {
                    "error": f"Group column '{group_by}' does not exist."
                }

        elif group_values is not None:
            return {
                "error": "A group_by column is required when group_values are provided."
            }

        # 6. Apply optional group selection
        if group_values is not None:

            if not group_values:
                return {
                    "error": "At least one group value must be provided."
                }

            selected_values = [
                str(value).casefold()
                for value in group_values
            ]

            working_df = working_df[
                working_df[group_by]
                .astype(str)
                .str.casefold()
                .isin(selected_values)
            ]

            if working_df.empty:
                return {
                    "error": "No records matched the selected groups."
                }

        # 7. Helper function to calculate IQR
        def calculate_iqr(data):

            values = data[column].dropna()

            # Handle groups without valid numerical values
            if values.empty:
                return {
                    "total_records": len(data),
                    "valid_values": 0,
                    "q1": None,
                    "q3": None,
                    "iqr": None,
                    "lower_bound": None,
                    "upper_bound": None,
                    "total_anomalies": 0,
                    "anomaly_records": [],
                    "warning": "No valid numerical values available for this group."
                }

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)

            anomaly_mask = (
                (data[column] < lower_bound) |
                (data[column] > upper_bound)
            )

            anomalies = data[anomaly_mask]

            return {
                "total_records": len(data),
                "valid_values": len(values),
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "total_anomalies": len(anomalies),
                "anomaly_records": anomalies.to_dict(
                    orient="records"
                ),
                "warning": (
                    "IQR is zero. Values different from the quartiles may be flagged as anomalies."
                    if iqr == 0
                    else None
                )
            }

        # 8. Analyse the entire dataset if no grouping is requested
        if not group_by:

            result = calculate_iqr(working_df)

            result["column"] = column

        # 9. Analyse each group separately
        else:

            group_results = {}

            for group_name, group_df in working_df.groupby(
                group_by,
                dropna=False
            ):

                group_result = calculate_iqr(group_df)

                display_name = (
                    "Missing values"
                    if pd.isna(group_name)
                    else str(group_name)
                )

                group_results[display_name] = group_result

            result = {
                "column": column,
                "group_by": group_by,
                "groups": group_results
            }

        return make_json_safe(result)

    return detect_anomalies
