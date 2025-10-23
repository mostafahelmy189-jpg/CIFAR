# main.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import logging
import uvicorn

from model_loader import load_model, predict_image
from preprocessing import preprocess_image

app = FastAPI(title="CIFAR-10 Image Classifier API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # غيّرها للدومينات اللي تسمحها لو محتاج أمان
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("backend")

# Load model at startup
model, class_names = load_model()
logger.info("✅ Model loaded successfully.")

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Expect multipart/form-data with field 'file'.
    Returns JSON: {class, confidence, predictions}
    """
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        processed = preprocess_image(image)  # shape (1, H, W, C)

        pred_class, confidence, predictions_dict = predict_image(model, processed, class_names)

        return {
            "class": pred_class,
            "confidence": confidence,
            "predictions": predictions_dict
        }

    except Exception as e:
        logger.exception("Error during prediction")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
