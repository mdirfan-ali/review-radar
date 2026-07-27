from app.services.rag import retrieve_policy

queries = [
    "refund",
    "money back",
    "return my order",
    "delivery delayed",
    "where is my package",
    "tracking number",
    "shipping time",
    "item damaged",
    "broken product",
    "warranty claim",
    "manufacturing defect"
]


for q in queries:
    print("=" * 60)
    print("Query:", q)
    print(retrieve_policy(q))
    print()