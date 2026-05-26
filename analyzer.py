import torch
import open_clip
from PIL import Image
import numpy as np
import cv2
from sklearn.cluster import KMeans

# -----------------------------
# CLIP MODEL
# -----------------------------
model, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-B-32',
    pretrained='laion2b_s34b_b79k'
)

# -----------------------------
# AI EMBEDDING
# -----------------------------
def get_embedding(image_path):

    image = preprocess(
        Image.open(image_path).convert("RGB")
    ).unsqueeze(0)

    with torch.no_grad():
        features = model.encode_image(image)

    features /= features.norm(dim=-1, keepdim=True)

    return features[0].cpu().numpy()

# -----------------------------
# COLOR PALETTE
# -----------------------------
def get_colors(img_path, count=5):

    img = cv2.imread(img_path)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = cv2.resize(img, (200, 200))

    pixels = img.reshape(-1, 3)

    kmeans = KMeans(
        n_clusters=count,
        n_init=10,
        random_state=42
    )

    kmeans.fit(pixels)

    colors = kmeans.cluster_centers_.astype(int)

    return colors