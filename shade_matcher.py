import json
import numpy as np

def lab_distance(lab1, lab2):
    return np.linalg.norm(np.array(lab1) - np.array(lab2))

def match_brand(user_lab, brand_name):
    with open("brands.json") as f:
        brands = json.load(f)

    if brand_name not in brands:
        return {"error": "Brand not found"}

    shades = brands[brand_name]

    results = []
    for shade in shades:
        dist = lab_distance(user_lab, shade["lab"])
        results.append({
            "name": shade["name"],
            "distance": dist
        })

    results = sorted(results, key=lambda x: x["distance"])

    return results[:3]