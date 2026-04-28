import cv2
import mediapipe as mp
import numpy as np
import json

image = cv2.imread("img2.jpg")

foundation_shades = [
    {"name": "Ivory", "lab": [200, 128, 128]},
    {"name": "Warm Beige", "lab": [170, 140, 150]},
    {"name": "Natural Beige", "lab": [160, 135, 140]},
    {"name": "Honey", "lab": [150, 145, 160]},
    {"name": "Caramel", "lab": [130, 150, 165]},
    {"name": "Mocha", "lab": [110, 140, 155]}
]

if image is None:
    print("Error: Image not found.")
    exit()

rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
h, w, _ = image.shape

mp_face_mesh = mp.solutions.face_mesh

with mp_face_mesh.FaceMesh(static_image_mode=True) as face_mesh:
    results = face_mesh.process(rgb_image)

    if not results.multi_face_landmarks:
        print("No face detected.")
        exit()
    distances = None
    for face_landmarks in results.multi_face_landmarks:

        # --- VALIDATION ---
        xs = [lm.x for lm in face_landmarks.landmark]
        ys = [lm.y for lm in face_landmarks.landmark]

        x_min, x_max = int(min(xs) * w), int(max(xs) * w)
        y_min, y_max = int(min(ys) * h), int(max(ys) * h)

        face_area = (x_max - x_min) * (y_max - y_min)
        ratio = face_area / (w * h)

        if ratio < 0.15:
            print("Come closer bestie!")
            exit()

        if ratio > 0.65:
            print("Too close!")
            exit()

        print("Image accepted!")

        # --- CHEEKS ---
        left = face_landmarks.landmark[234]
        right = face_landmarks.landmark[454]

        lx, ly = int(left.x * w), int(left.y * h)
        rx, ry = int(right.x * w), int(right.y * h)

        # --- NOSE SHIFT ---
        nose = face_landmarks.landmark[1]
        nx, ny = int(nose.x * w), int(nose.y * h)

        alpha = 0.4

        lx_new = int((1 - alpha) * lx + alpha * nx)
        ly_new = int((1 - alpha) * ly + alpha * ny)

        rx_new = int((1 - alpha) * rx + alpha * nx)
        ry_new = int((1 - alpha) * ry + alpha * ny)

        # --- DRAW ---
        box_size = int(0.03 * w)

        cv2.rectangle(image,
                      (lx_new - box_size, ly_new - box_size),
                      (lx_new + box_size, ly_new + box_size),
                      (0, 255, 0), 2)

        cv2.rectangle(image,
                      (rx_new - box_size, ry_new - box_size),
                      (rx_new + box_size, ry_new + box_size),
                      (0, 255, 0), 2)

        # --- EXTRACT PIXELS ---
        left_region = image[
            ly_new - box_size: ly_new + box_size,
            lx_new - box_size: lx_new + box_size
        ]

        right_region = image[
            ry_new - box_size: ry_new + box_size,
            rx_new - box_size: rx_new + box_size
        ]

        combined = np.vstack((
            left_region.reshape(-1, 3),
            right_region.reshape(-1, 3)
        ))

        filtered = combined[
            (combined[:,0] > 40) & (combined[:,0] < 220) &
            (combined[:,1] > 40) & (combined[:,1] < 220) &
            (combined[:,2] > 40) & (combined[:,2] < 220)
        ]

        if len(filtered) == 0:
            print("Could not extract clean skin pixels")
            exit()

        # --- COLOR ---
        avg_bgr = np.mean(filtered, axis=0)
        avg_rgb = avg_bgr[::-1]

        print("Average RGB:", avg_rgb)

        avg_bgr_uint8 = np.uint8([[avg_bgr]])
        lab = cv2.cvtColor(avg_bgr_uint8, cv2.COLOR_BGR2LAB)[0][0]

        print("LAB:", lab)
        # --- SKIN TONE ---
        L = lab[0]

        if L > 180:
            tone = "Light"
        elif L > 140:
            tone = "Medium"
        else:
            tone = "Deep"

        # --- UNDERTONE ---
        a = int(lab[1])
        b = int(lab[2])

        if abs(a - b) < 5:
            undertone = "Neutral"
        elif b > a:
            undertone = "Warm"
        else:
            undertone = "Cool"

        print("Skin Tone:", tone)
        print("Undertone:", undertone)

        # --- MATCHING (TOP 3) ---
        def lab_distance(lab1, lab2):
            return np.linalg.norm(np.array(lab1) - np.array(lab2))

        distances = []

        for shade in foundation_shades:
            dist = lab_distance(lab, shade["lab"])
            distances.append({
                "name": shade["name"],
                "distance": dist
            })
        distances = sorted(distances, key=lambda x: x["distance"])
        print("\nTop 3 Recommended Shades:")
        for i in range(3):
            print(f"{i+1}. {distances[i]['name']} (Distance: {distances[i]['distance']:.2f})")

        break
    if distances is None:
         print("Skin analysis failed.")
         exit()

top_shades = [d["name"] for d in distances[:3]]

output = {
    "tone": tone,
    "undertone": undertone,
    "top_shades": top_shades,
    "lab": lab.tolist()
}

with open("data.json", "w") as f:
    json.dump(output, f)

print("Saved analysis to data.json ✅")

cv2.imshow("Cheek Regions", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

