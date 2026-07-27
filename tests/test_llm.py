from app.services.llm import draft_reply

review = """
I received a damaged product.
I am very disappointed.
"""

policy = """
Customers can return products within 30 days.
Refunds are processed within 5 business days.
"""

reply = draft_reply(review, policy)

print(reply)