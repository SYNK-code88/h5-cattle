# backend.py
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import io
from PIL import Image
from custom_layers import CUSTOM_OBJECTS  # Import your custom layers dictionary

# Initialize FastAPI app
app = FastAPI(title="Cattle Breed Prediction API")

# Load the model with custom layers
model = load_model("cattle_breed_model.h5", custom_objects=CUSTOM_OBJECTS)

# Define class labels (replace with your actual classes)
CLASS_NAMES = ["Breed_A", "Breed_B", "Breed_C"]  # Example: ["Holstein", "Jersey", "Angus"]

# Image preprocessing function
def preprocess_image(file: bytes, target_size=(224, 224)):
    img = Image.open(io.BytesIO(file)).convert("RGB")
    img = img.resize(target_size)
    img_array = np.array(img) / 255.0  # Normalize to 0-1
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

# Health check endpoint
@app.get("/")
def read_root():
    return {"status": "API is running"}

# Prediction endpoint
@app.post("/predict")
async def predict_cattle_breed(file: UploadFile = File(...)):
    try:
        img_bytes = await file.read()
        preprocessed_img = preprocess_image(img_bytes)

        # Make prediction
        predictions = model.predict(preprocessed_img)
        predicted_index = np.argmax(predictions)
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = float(np.max(predictions))

        return JSONResponse(
            content={
                "predicted_class": predicted_class,
                "confidence": confidence
            }
        )
    except Exception as e:
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )
