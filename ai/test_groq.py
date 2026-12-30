
import streamlit as st
from ai.copilot import get_business_insight

st.set_page_config(page_title="Groq AI Test")

st.title("InsightFlow AI - Groq Connection Test")

test_context = """
Total Revenue: £250,000
Total Orders: 5,000
Total Customers: 1,200
Top Country: United Kingdom
"""

if st.button("Test AI Copilot"):
    with st.spinner("Generating AI insights..."):

        answer = get_business_insight(
            "Give me three business insights from this data.",
            test_context
        )

    st.subheader("AI Response")
    st.write(answer)
