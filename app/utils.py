from PIL import Image, ImageDraw, ImageFont
import numpy as np
import io

def preprocess_image(image: Image.Image, size=(768, 384)):
    image = image.resize(size, Image.BILINEAR)
    arr = np.array(image) / 255.0
    return np.expand_dims(arr, axis=0)

def predict_mask(model, input_image: Image.Image):
    input_tensor = preprocess_image(input_image)
    pred = model.predict(input_tensor)[0]
    return np.argmax(pred, axis=-1).astype(np.uint8)

def render_overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    class_colors = {
        0: ((0, 0, 0), "void"),
        1: ((255, 0, 0), "flat"),
        2: ((255, 128, 0), "construction"),
        3: ((255, 255, 0), "object"),
        4: ((0, 255, 0), "nature"),
        5: ((0, 255, 255), "sky"),
        6: ((0, 0, 255), "human"),
        7: ((255, 0, 255), "vehicle"),
    }

    # Création du masque coloré
    color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, (color, _) in class_colors.items():
        color_mask[mask == class_id] = color

    color_mask_img = Image.fromarray(color_mask).resize(image.size, Image.NEAREST)
    overlay = Image.blend(image.convert("RGBA"), color_mask_img.convert("RGBA"), alpha=0.6)

    # Ajout de la légende
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()
    x, y = 10, 10
    rect_size = 15
    padding = 5

    for class_id, (color, label) in class_colors.items():
        draw.rectangle([x, y, x + rect_size, y + rect_size], fill=color)
        draw.text((x + rect_size + padding, y), label, fill=(255, 255, 255), font=font)
        y += rect_size + padding

    return overlay

