
import pandas as pd
from langchain.tools import tool
from tools.serialization import make_json_safe


def create_chart_tool(df: pd.DataFrame):

    @tool
    def create_chart(
        chart_type: str,
        x_column: str,
        y_column: str = "",
        aggregation: str = "sum",
        filter_column: str = "",
        filter_values: list[str] = None
    ) -> dict:
        """
        Prepare data for a chart using the uploaded dataset.

        Supported chart types: bar, line, pie, histogram, scatter.
        Supported aggregations: sum, mean, median, count.

        Optional filtering:
        Use filter_column and filter_values to restrict the
        dataset before creating the chart.

        Use this tool when the user requests a chart or visualization.
        """

        # 1. Check for an empty dataset
        if df.empty:
            return {
                "error": "Cannot create a chart because the dataset is empty."
            }

        working_df = df.copy()

        # 2. Apply optional filtering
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

        # 3. Validate chart type
        valid_chart_types = [
            "bar", "line", "pie", "histogram", "scatter"
        ]

        if chart_type not in valid_chart_types:
            return {
                "error": "Unsupported chart type."
            }

        # 4. Validate x column
        if x_column not in working_df.columns:
            return {
                "error": f"Column '{x_column}' does not exist."
            }

        # 5. Histogram needs only one column
        if chart_type == "histogram":

            chart_data = working_df[[x_column]].dropna()

            chart_data = chart_data.rename(
                columns={x_column: "x"}
            )

        else:

            # Other chart types need a y column
            if not y_column or y_column not in working_df.columns:
                return {
                    "error": f"Invalid or missing y column: '{y_column}'."
                }

            # 6. Scatter requires numerical columns
            if chart_type == "scatter":

                if not pd.api.types.is_numeric_dtype(working_df[x_column]):
                    return {
                        "error": "Scatter x column must be numeric."
                    }

                if not pd.api.types.is_numeric_dtype(working_df[y_column]):
                    return {
                        "error": "Scatter y column must be numeric."
                    }

                chart_data = working_df[
                    [x_column, y_column]
                ].dropna()

                chart_data = chart_data.rename(
                    columns={
                        x_column: "x",
                        y_column: "y"
                    }
                )

            else:

                # 7. Validate aggregation
                valid_aggregations = [
                    "sum", "mean", "median", "count"
                ]

                if aggregation not in valid_aggregations:
                    return {
                        "error": "Unsupported aggregation."
                    }

                # Numerical values are required for these aggregations
                if aggregation in ["sum", "mean", "median"]:

                    if not pd.api.types.is_numeric_dtype(working_df[y_column]):
                        return {
                            "error": "Selected aggregation requires a numeric y column."
                        }

                # 8. Group records and aggregate values
                chart_data = (
                    working_df.groupby(
                        x_column,
                        dropna=False
                    )[y_column]
                    .agg(aggregation)
                    .reset_index(name="value")
                )

                chart_data = chart_data.rename(
                    columns={x_column: "x"}
                )

        # 9. Check whether usable chart data exists
        if chart_data.empty:
            return {
                "error": "No valid data is available to create this chart."
            }

        if chart_type != "histogram" and chart_type != "scatter":

            if not chart_data["value"].notna().any():
                return {
                    "error": "No valid aggregated values are available for this chart."
                }

        # 10. Return results
        result = {
            "chart_type": chart_type,
            "x_column": x_column,
            "y_column": y_column,
            "aggregation": aggregation,
            "filter_column": filter_column,
            "filter_values": filter_values,
            "data": chart_data.to_dict(orient="records")
        }

        return make_json_safe(result)

    return create_chart
