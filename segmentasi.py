import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

# =========================
# PATH
# =========================
input_folder = "banana_database"
output_base = "output"

folders = {
    "threshold": os.path.join(output_base, "thresholding"),
    "kmeans": os.path.join(output_base, "kmeans"),
    "edge": os.path.join(output_base, "edge"),
    "region": os.path.join(output_base, "region"),
    "report": os.path.join(output_base, "report"),
}

for path in folders.values():
    os.makedirs(path, exist_ok=True)

# =========================
# TOTAL PIXEL TRACKING
# =========================
total_threshold = 0
total_kmeans = 0
total_edge = 0
total_region = 0

# =========================
# PROCESS DATASET
# =========================
for filename in os.listdir(input_folder):
    path = os.path.join(input_folder, filename)

    img = cv2.imread(path)
    if img is None:
        continue

    img = cv2.resize(img, (300, 300))
    name = os.path.splitext(filename)[0]

    # =========================
    # PREPROCESSING
    # =========================
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)

    # =========================
    # 1. THRESHOLDING
    # =========================
    lower_yellow = np.array([18, 80, 80])
    upper_yellow = np.array([35, 255, 255])

    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    threshold_result = cv2.bitwise_and(img, img, mask=mask)

    total_threshold += np.sum(mask > 0)

    cv2.imwrite(os.path.join(folders["threshold"], f"{name}.jpg"), threshold_result)

    # =========================
    # 2. K-MEANS
    # =========================
    pixel_values = blur.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)

    k = 4
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

    _, labels, centers = cv2.kmeans(
        pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )

    centers = np.uint8(centers)

    scores = centers[:, 1] + centers[:, 2]
    yellow_index = np.argmax(scores)

    mask_kmeans = (labels.flatten() == yellow_index)
    mask_kmeans = mask_kmeans.reshape(img.shape[:2])

    kmeans_result = np.zeros_like(img)
    kmeans_result[mask_kmeans] = img[mask_kmeans]

    total_kmeans += np.sum(mask_kmeans)

    cv2.imwrite(os.path.join(folders["kmeans"], f"{name}.jpg"), kmeans_result)

    # =========================
    # 3. EDGE BASED
    # =========================
    edges = cv2.Canny(gray, 80, 160)

    edge_result = cv2.bitwise_and(img, img, mask=edges)

    total_edge += np.sum(edges > 0)

    cv2.imwrite(os.path.join(folders["edge"], f"{name}.jpg"), edge_result)

    # =========================
    # 4. REGION BASED
    # =========================
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    num_labels, labels_cc = cv2.connectedComponents(binary)

    region_result = np.zeros_like(img)
    region_count = 0

    for label in range(1, num_labels):
        mask_region = (labels_cc == label).astype(np.uint8) * 255
        region_count += np.sum(mask_region > 0)

        region_result = cv2.bitwise_or(
            region_result,
            cv2.bitwise_and(img, img, mask=mask_region)
        )

    total_region += region_count

    cv2.imwrite(os.path.join(folders["region"], f"{name}.jpg"), region_result)

    print(f"Processed: {filename}")

# =========================
# GRAFIK
# =========================
methods = ["Thresholding", "K-Means", "Edge-Based", "Region-Based"]
values = [total_threshold, total_kmeans, total_edge, total_region]

plt.figure(figsize=(8,5))
plt.bar(methods, values)

plt.title("Perbandingan Jumlah Pixel Segmentasi")
plt.xlabel("Metode")
plt.ylabel("Jumlah Pixel")

graph_path = os.path.join(folders["report"], "segmentation_chart.png")
plt.savefig(graph_path)
plt.show()

print("DONE - semua output + grafik tersimpan di folder output/")