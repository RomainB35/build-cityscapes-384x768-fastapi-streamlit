from fastapi import FastAPI, File, UploadFile, Query
from fastapi.responses import StreamingResponse
from PIL import Image
import io
from app.model_loader import load_segmentation_model
from app.utils import predict_mask, render_overlay

app = FastAPI(root_path="/fastapi")
model = load_segmentation_model("app/downloaded_model/data/model.keras")

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    return_type: str = Query("overlay", enum=["mask", "overlay"])
):
    img = Image.open(file.file).convert("RGB")
    resized_img = img.resize((768, 384), Image.BILINEAR)
    mask = predict_mask(model, resized_img)

    if return_type == "mask":
        output = Image.fromarray(mask, mode="L")
    else:
        output = render_overlay(resized_img, mask)

    buffer = io.BytesIO()
    output.save(buffer, format="PNG")
    buffer.seek(0)

    return StreamingResponse(buffer, media_type="image/png")

