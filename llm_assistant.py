import json
from shade_matcher import match_brand


from google import genai
import os

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


models = client.models.list()

for m in models:
    print(m.name)

# Load CV output
with open("data.json") as f:
    user_data = json.load(f)

user_lab = user_data["lab"]

brand = input("Enter brand (Maybelline / Lakme): ")

matches = match_brand(user_lab, brand)

print("\nTop Matches:")
for m in matches:
    print(m["name"], "-> distance:", round(m["distance"], 2))

prompt = f"""
User skin tone: {user_data['tone']}
Undertone: {user_data['undertone']}

Top matching shades for {brand}:
{matches}

Explain which shade is best and why in a friendly tone.
Do NOT invent new shades.
"""

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=prompt
)

print("\nAI Makeup Assistant:\n")
print(response.text)