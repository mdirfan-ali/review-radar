from fastapi import FastAPI
from app.schemas import ReviewIn
from app.services.agent import run_agent
from app.services.ml_model import classify

app = FastAPI(title="Review Radar")

@app.post("/classify")
def classify_ep(body: ReviewIn):
    return {"label": classify(body.text)}

@app.post("/handle")
def handle_ep(body: ReviewIn):
    return {"reply": run_agent(body.text)}