from google import genai
from google.genai import types
from app.config import settings
from app.services.ml_model import classify
from app.services.rag import retrieve_policy

client = genai.Client(api_key=settings.gemini_api_key)

def classify_review(text: str) -> str:
    """Return the sentiment (positive or negative) of a customer review."""
    return classify(text)

def retrieve_policy_tool(query: str) -> str:
    """Find the most relevant store policy (shipping, returns, warranty) for a query."""
    return retrieve_policy(query)

def run_agent(review: str) -> str:
    resp = client.models.generate_content(
        model=settings.llm_model,
        contents=(
            "You are an e-commerce support agent. Handle this review end-to-end: "
            "first classify it; if negative, look up the relevant policy; "
            "then draft a short empathetic reply grounded ONLY in that policy.\n\n"
            f"Review:\n{review}"
        ),
        config=types.GenerateContentConfig(
            tools=[classify_review, retrieve_policy_tool],
        ),
    )
    return resp.text