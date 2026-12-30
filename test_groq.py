
import streamlit as st
from ai.copilot import get_business_insight

st.set_page_config(
    page_title="InsightFlow AI - Groq Test",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 InsightFlow AI")
st.subheader("GenAI Business Copilot Test")

test_context = """
Total Revenue: £250,000
Total Orders: 5,000
Total Customers: 1,200
Top Country: United Kingdom
"""

question = st.text_area(
    "Ask your business question",
    value="Give me three business insights from this data."
)

if st.button("Generate AI Insights", type="primary"):

    with st.spinner("AI is analyzing your business data..."):

        answer = get_business_insight(
            question,
            test_context
        )

    st.markdown("### AI Response")
    st.write(answer)
