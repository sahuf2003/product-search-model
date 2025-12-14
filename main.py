import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------
# CONFIG
# ----------------------
MODEL_NAME = "all-MiniLM-L6-v2"
THRESHOLD = 0.65   # 78%
QUERY = "beautiful 10k gold ring"

# ----------------------
# LOAD MODEL
# ----------------------
model = SentenceTransformer(MODEL_NAME)

# ----------------------
# LOAD PRODUCTS
# ----------------------
with open("products.json", "r", encoding="utf-8") as f:
    products = json.load(f)

# ----------------------
# CLEAN & BUILD TEXT
# ----------------------
def clean(value):
    if not value:
        return None
    if isinstance(value, str) and value.lower() in ["{null}", "null"]:
        return None
    return value

def list_to_text(label, value):
    if isinstance(value, list):
        value = [v for v in value if v]
        if value:
            return f"{label}: {', '.join(value)}"
    return None

def build_text(p):
    parts = [
        clean(p.get("Product Title")),
        f"Category: {clean(p.get('Category'))}" if clean(p.get("Category")) else None,
        f"Product type: {clean(p.get('Product Type'))}" if clean(p.get("Product Type")) else None,
        f"Gender: {clean(p.get('Gender'))}" if clean(p.get("Gender")) else None,
        f"Metal type: {clean(p.get('Metal Type'))}" if clean(p.get("Metal Type")) else None,
        f"Metal purity: {clean(p.get('Metal Purity'))}" if clean(p.get("Metal Purity")) else None,
        f"Gold weight: {clean(p.get('Gold Weight'))}" if clean(p.get("Gold Weight")) else None,
        list_to_text("Studded with", p.get("Studded")),
        list_to_text("Stone setting", p.get("Stone Setting")),
        f"Metal color: {clean(p.get('Metal Color'))}" if clean(p.get("Metal Color")) else None,
    ]
    return ". ".join([x for x in parts if x])

# ----------------------
# EMBED PRODUCTS
# ----------------------
texts = [build_text(p) for p in products]
embeddings = model.encode(texts, normalize_embeddings=True)

# ----------------------
# EMBED QUERY
# ----------------------
query_embedding = model.encode(QUERY, normalize_embeddings=True)

# ----------------------
# SIMILARITY
# ----------------------
scores = cosine_similarity([query_embedding], embeddings)[0]

# ----------------------
# FILTER BY THRESHOLD
# ----------------------
results = []

for product, score in zip(products, scores):
    if score >= THRESHOLD:
        results.append({
            "id": product["id"],
            "title": product["Product Title"],
            "product_type": product["Product Type"],
            "category": product["Category"],
            "score": round(float(score), 3)
        })
      
if not results:
    THRESHOLD = THRESHOLD - 0.10
    for product, score in zip(products, scores):
        if score >= THRESHOLD:
            results.append({
                "id": product["id"],
                "title": product["Product Title"],
                "product_type": product["Product Type"],
                "category": product["Category"],
                "score": round(float(score), 3)
                })

results.sort(key=lambda x: x["score"], reverse=True)

# ----------------------
# OUTPUT
# ----------------------
print(f"Final Threshold is {THRESHOLD}")
print("\nMATCHING PRODUCTS (>= 78%)\n")

for r in results:
    print(f"{r['title']} | {r['product_type']} | score: {r['score']}")
