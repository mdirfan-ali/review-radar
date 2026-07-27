from app.services.agent import run_agent

review = "The product arrived broken and no one replied!"

response = run_agent(review)

print(response)