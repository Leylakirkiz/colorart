import os
import json
from analyzer import get_embedding, get_colors

DATABASE = []

folder = "art_library"

files = [
    f for f in os.listdir(folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print(f"{len(files)} artwork analyzing...")

for file in files:

    path = os.path.join(folder, file)

    try:

        embedding = get_embedding(path).tolist()

        palette = get_colors(path).tolist()

        DATABASE.append({
            "name": file,
            "embedding": embedding,
            "palette": palette
        })

        print(f"Processed: {file}")

    except Exception as e:

        print(f"ERROR: {file}")
        print(e)

with open("ai_database.json", "w") as f:

    json.dump(DATABASE, f)

print("DONE")