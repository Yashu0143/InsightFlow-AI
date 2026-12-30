
# InsightFlow AI
### Intelligent Business Analytics and Prediction Platform

InsightFlow AI is an AI-powered business analytics platform that transforms retail transaction data into actionable business insights using Machine Learning, data analytics, and Generative AI.

## Features

- **Business Overview:** Track revenue, orders, customers, and products.
- **Sales Analytics:** Analyze monthly revenue, top products, and country performance.
- **Data Explorer:** Explore datasets, missing values, and data quality.
- **Sales Forecasting:** Predict upcoming sales using XGBoost.
- **Anomaly Detection:** Identify unusual sales patterns using Isolation Forest.
- **Customer Segmentation:** Segment customers using RFM analysis and K-Means clustering.
- **AI Business Copilot:** Generate business insights and recommendations using Groq LLM.

## Application Screenshots

### 1. Overview Dashboard
![Overview Top](screenshots/overview-top.png)
![Overview Bottom](screenshots/overview-bottom.png)

### 2. Sales Analytics
![Sales Analytics](screenshots/sales-analytics.png)

### 3. Data Explorer
![Data Explorer](screenshots/data-explorer.png)

### 4. Sales Forecasting
![Forecast Lab](screenshots/forecast-lab.png)

### 5. Anomaly Detection
![Anomaly Monitor](screenshots/anomaly-monitor.png)

### 6. Customer Segmentation
![Customer Segmentation](screenshots/customer-segmentation.png)


## Tech Stack

- Python
- Streamlit
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Plotly
- Groq API
- Machine Learning
- Generative AI

## Project Structure

```text
InsightFlow-AI/
│
├── ai/
│   └── copilot.py
│
├── models/
│   ├── forecasting.py
│   └── customer_segmentation.py
│
├── .streamlit/
│   └── secrets.toml
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd InsightFlow-AI
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Groq API

Create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "YOUR_GROQ_API_KEY"
```

Never upload your API key to GitHub.

### 4. Run the application

```bash
streamlit run app.py
```

## Dataset

This project uses the UCI Online Retail dataset.

Dataset: https://archive.ics.uci.edu/dataset/352/online+retail

Upload your CSV or Excel retail dataset through the application.

## Machine Learning Models

| Feature | Algorithm |
|---|---|
| Sales Forecasting | XGBoost |
| Anomaly Detection | Isolation Forest |
| Customer Segmentation | K-Means |
| Customer Analysis | RFM Analysis |
| Business Copilot | Groq LLM |

## Future Improvements

- Interactive business reporting
- Advanced forecasting models
- Automated PDF report generation
- FastAPI backend integration
- Database integration
- Role-based user authentication

## Author

B.Tech Computer Science and Engineering  
Artificial Intelligence and Machine Learning

## License

MIT License
```

## Live Demo

Experience InsightFlow AI:
[Launch Live Application](https://insightflow-ai-cxacsiowxj2yzvarzecxhu.streamlit.app/)
