# AI Data Analyst Agent

An AI-powered, domain-independent data analysis assistant built using **LangChain, Google Gemini, Python, and Streamlit**. It allows users to upload datasets and interact with their data using natural language.

## Features

- **Dataset Inspection:** Explore dataset structure, columns, data types, missing values, and sample records.
- **Statistical Analysis:** Calculate mean, median, mode, minimum, maximum, standard deviation, and other statistical measures.
- **Data Filtering:** Filter records using conditions such as equals, greater than, less than, and contains.
- **Data Visualization:** Generate interactive bar charts, line charts, pie charts, histograms, and scatter plots.
- **Anomaly Detection:** Identify potential outliers using the Interquartile Range (IQR) method.
- **Automated Reports:** Generate comprehensive dataset summary reports.
- **PDF Report Generation:** Create downloadable PDF reports when explicitly requested.

## Tech Stack

- **Programming Language:** Python
- **AI Framework:** LangChain
- **LLM:** Google Gemini
- **Data Processing:** Pandas, NumPy
- **Visualization:** Plotly
- **Web Framework:** Streamlit
- **PDF Generation:** ReportLab, Kaleido

## Project Structure

```text
AI_Data_Analyst_Agent/
│
├── agent/
│   ├── __init__.py
│   ├── agent.py
│   └── response_schema.py
│
├── tools/
│   ├── __init__.py
│   ├── inspection.py
│   ├── statistics.py
│   ├── filtering.py
│   ├── visualization.py
│   ├── anomalies.py
│   ├── reporting.py
│   ├── serialization.py
│   └── pdf_generator.py
│
├── app.py
├── requirements.txt
├── .env
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

git clone https://github.com/SreenathiK/AI-Data-Analyst-Agent.git
cd AI-Data-Analyst-Agent


### 2. Create a virtual environment


python -m venv venv


Activate it on Windows:


venv\Scripts\activate


### 3. Install dependencies


pip install -r requirements.txt

### 4. Configure your Gemini API key

Create a `.env` file in the project root directory:


GOOGLE_API_KEY=your_gemini_api_key


Get your API key from [Google AI Studio](https://aistudio.google.com/).


### 5. Run the application


streamlit run app.py


The application will open in your browser.

## How to Use

1. Launch the application.
2. Upload a CSV or Excel dataset.
3. Ask questions about your dataset using natural language.
4. The AI agent selects the appropriate analytical tools.
5. View the results, statistics, visualizations, and reports.
6. Request a downloadable PDF report when needed.

## Future Improvements

- Expand analytical capabilities.
- Improve agent reasoning and tool selection.
- Add more advanced data analysis features.
- Enhance report generation and visualization.

---

**Developed as an AI and Data Science project.**