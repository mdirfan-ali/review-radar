from google import genai
from app.config import settings


client = genai.Client(api_key=settings.gemini_api_key)

def draft_reply(review: str, policy: str) -> str:
    prompt = (
        "You are a polite e-commerce support agent.\n"
        f"Customer review:\n{review}\n\n"
        f"Relevant store policy (use ONLY this, do not invent):\n{policy}\n\n"
        "Write a short, empathetic reply grounded in the policy."
    )
    resp = client.models.generate_content(model=settings.llm_model, contents=prompt)
    return resp.text