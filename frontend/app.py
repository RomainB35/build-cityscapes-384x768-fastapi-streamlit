import streamlit as st
import requests
from PIL import Image, ImageDraw, ImageFont
import os
import io
import numpy as np
import re  # ✅ Ajout pour extraire les IDs proprement

API_URL = "http://localhost:8000/predict"
IMAGES_DIR = os.path.join(os.path.dirname(__file__), "images")
SIZE = (768, 384)  # (width, height)

CLASS_COLORS = {
    0: ((0, 0, 0), "void"),
    1: ((255, 0, 0), "flat"),
    2: ((255, 128, 0), "construction"),
    3: ((255, 255, 0), "object"),
    4: ((0, 255, 0), "nature"),
    5: ((0, 255, 255), "sky"),
    6: ((0, 0, 255), "human"),
    7: ((255, 0, 255), "vehicle"),
}

def load_image(path):
    return Image.open(path).convert("RGB")

def load_mask(path):
    return Image.open(path).convert("L")

def render_overlay(image: Image.Image, mask: Image.Image):
    image = image.resize(SIZE, Image.BILINEAR)
    mask = mask.resize(SIZE, Image.NEAREST)

    mask_arr = np.array(mask)
    color_mask = np.zeros((*mask_arr.shape, 3), dtype=np.uint8)
    for class_id, (color, _) in CLASS_COLORS.items():
        color_mask[mask_arr == class_id] = color

    overlay = Image.blend(image.convert("RGBA"), Image.fromarray(color_mask).convert("RGBA"), alpha=0.6)

    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()
    x, y = 10, 10
    for class_id, (color, label) in CLASS_COLORS.items():
        draw.rectangle([x, y, x+15, y+15], fill=color)
        draw.text((x+20, y), label, fill=(255, 255, 255), font=font)
        y += 20

    return overlay

st.title("🧠 Segmentation Cityscapes - Comparaison Prédiction vs Réel")

# ✅ Extraction et tri des IDs
image_ids = sorted(
    [int(m.group(1)) for f in os.listdir(IMAGES_DIR)
     if (m := re.match(r"img_(\d+)\.png", f))]
)

selected_id = st.selectbox("Choisissez une image :", image_ids)

img_path = os.path.join(IMAGES_DIR, f"img_{selected_id}.png")
mask_path = os.path.join(IMAGES_DIR, f"mask_{selected_id}.png")

image = load_image(img_path)
st.subheader("Image réelle")
st.image(image, caption="Image d'entrée", use_container_width=True)

if os.path.exists(mask_path):
    st.subheader("Overlay réel (image + masque)")
    mask = load_mask(mask_path)
    overlay_real = render_overlay(image, mask)
    st.image(overlay_real, use_container_width=True)
else:
    st.warning("Masque réel non trouvé.")

if st.button("Prédire via API"):
    with open(img_path, "rb") as f:
        response = requests.post(API_URL, files={"file": f}, params={"return_type": "overlay"})

    if response.status_code == 200:
        pred_overlay = Image.open(io.BytesIO(response.content))
        st.subheader("Overlay prédit (image + masque)")
        st.image(pred_overlay, use_container_width=True)
    else:
        st.error(f"Erreur de prédiction : {response.status_code}")

