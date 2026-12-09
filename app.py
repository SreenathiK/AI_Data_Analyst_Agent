import streamlit as st
import pandas as pd
import json
import plotly.express as px
from agent.agent import create_data_agent
from tools.pdf_generator import generate_pdf_report

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide"
)
st.markdown("""
<style>

/* Main application container */
.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

/* Left-align headings */
h1, h2, h3 {
    text-align: left;
}

/* Improve dataframe appearance */
[data-testid="stDataFrame"] {
    width: 100%;
}

/* Improve input spacing */
.stTextInput {
    margin-bottom: 1rem;
}

</style>
""", unsafe_allow_html=True)

def extract_response_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, dict):

        # Extract actual text from a dictionary block
        if isinstance(content.get("text"), str):
            return content["text"]

        # Handle nested content
        if "content" in content:
            return extract_response_text(content["content"])

        return ""

    if isinstance(content, list):

        text_parts = []

        for block in content:

            extracted = extract_response_text(block)

            if extracted:
                text_parts.append(extracted)

        return "\n".join(text_parts)

    # Handle LangChain content block objects
    if getattr(content, "type", None) == "text":

        return getattr(content, "text", "")

    return ""

def extract_chart_result(response):

    for message in reversed(response["messages"]):

        if getattr(message, "name", None) == "create_chart":

            content = message.content

            if isinstance(content, dict):
                return content

            if isinstance(content, str):
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    return None

    return None


def display_chart(chart_result):

    chart_type = chart_result["chart_type"]

    chart_df = pd.DataFrame(chart_result["data"])

    x_column = chart_result["x_column"]
    y_column = chart_result["y_column"]

    if chart_type == "bar":

        fig = px.bar(
            chart_df,
            x="x",
            y="value",
            title=f"{y_column} by {x_column}",
            color_discrete_sequence=["#636EFA"]
        )

    elif chart_type == "line":

        fig = px.line(
            chart_df,
            x="x",
            y="value",
            title=f"{y_column} by {x_column}",
            color_discrete_sequence=["#636EFA"]
        )

    elif chart_type == "pie":

        fig = px.pie(
            chart_df,
            names="x",
            values="value",
            title=f"{y_column} by {x_column}",
            color_discrete_sequence=["#636EFA"]
        )

    elif chart_type == "histogram":

        fig = px.histogram(
            chart_df,
            x="x",
            title=f"Distribution of {x_column}",
            color_discrete_sequence=["#636EFA"]
        )

    elif chart_type == "scatter":

        fig = px.scatter(
            chart_df,
            x="x",
            y="y",
            title=f"{y_column} vs {x_column}",
            color_discrete_sequence=["#636EFA"]
        )

    st.plotly_chart(fig, width="stretch")

    return fig


st.title("AI Data Analyst Agent")

st.write(
    "Upload a CSV or Excel file and ask questions "
    "about your dataset."
)

# 1. Upload dataset
uploaded_file = st.file_uploader(
    "Choose your dataset",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is not None:

    # 2. Read uploaded file
    file_name = uploaded_file.name.lower()
    display_name = uploaded_file.name.upper()
    if file_name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)

    elif file_name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file)

    else:
        st.error("Unsupported file format.")
        st.stop()

    # 3. Store dataset in Streamlit session
    st.session_state["df"] = df
    st.session_state["file_name"] = uploaded_file.name

    st.success(f"Uploaded: {display_name}")

    # 4. Display dataset preview
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.write("Rows:", len(df))
    st.write("Columns:", len(df.columns))

    # 5. Create agent using uploaded dataset
    agent = create_data_agent(df)

    # 6. Ask a question
    st.subheader("Ask your Data Analyst")

    question = st.text_input(
        "Enter your question",
        placeholder="What columns are available in this dataset?"
    )

    if st.button("Analyse"):

        if question.strip():

            with st.spinner("Analysing your dataset..."):

                response = agent.invoke({
                    "messages": [
                        {
                            "role": "user",
                            "content": question
                        }
                    ]
                })
            structured_result = response["structured_response"]

            answer = structured_result.answer
            generate_pdf = structured_result.generate_pdf

            st.subheader("Agent's Answer")
            st.markdown(answer)
            chart_result = extract_chart_result(response)
            chart_fig = None
            if chart_result:

                st.subheader("Data Visualization")
                chart_fig = display_chart(chart_result)
            if generate_pdf:

                pdf_bytes = generate_pdf_report(
                    question=question,
                    answer=answer,
                    chart_fig=chart_fig
                )

                st.download_button(
                    label="Download PDF Report",
                    data=pdf_bytes,
                    file_name="AI_Data_Analysis_Report.pdf",
                    mime="application/pdf"
                )

        else:
            st.warning("Please enter a question.")