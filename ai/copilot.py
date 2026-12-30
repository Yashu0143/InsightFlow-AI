
import streamlit as st
from groq import Groq

# Current supported Groq model
MODEL_NAME = "openai/gpt-oss-120b"


def get_business_insight(question, business_context):
    """
    Generate business insights using Groq LLM.
    """

    if not question or not question.strip():
        return "Please enter a question."

    if not business_context:
        return "Business data is not available."

    try:
        # Read API key securely
        api_key = st.secrets.get("GROQ_API_KEY")

        if not api_key:
            return "GROQ_API_KEY is missing. Check .streamlit/secrets.toml."

        # Initialize Groq client
        client = Groq(api_key=api_key)

        # System instructions
        system_prompt = """
        You are InsightFlow AI, an intelligent business analytics assistant.

        Your job is to help business owners understand their sales data.

        Follow these rules:

        1. Answer using only the supplied business data.
        2. Never invent revenue figures or statistics.
        3. If information is unavailable, clearly mention it.
        4. Explain insights in simple business language.
        5. Give practical business recommendations.
        6. Separate facts from assumptions.
        7. Use headings and bullet points where appropriate.
        8. Keep answers clear and professional.
        """

        user_prompt = f"""
        BUSINESS DATA SUMMARY:

        {business_context}

        USER QUESTION:

        {question}

        Analyze the available data and provide useful insights.
        """

        # Send request to Groq
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0.3,
            max_completion_tokens=2000
        )

        return response.choices[0].message.content

    except KeyError:
        return "API key configuration error. Check your secrets.toml file."

    except Exception as error:
        return f"AI Copilot error: {str(error)}"
