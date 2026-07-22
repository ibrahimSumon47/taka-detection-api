from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from PIL import Image
import io
import os

# Mapping from class codes to human-readable denomination names
DENOMINATION_MAP = {
    "2b": "2 Taka (Back)", "2f": "2 Taka (Front)",
    "5b": "5 Taka (Back)", "5f": "5 Taka (Front)",
    "10b": "10 Taka (Back)", "10f": "10 Taka (Front)",
    "20b": "20 Taka (Back)", "20f": "20 Taka (Front)",
    "50b": "50 Taka (Back)", "50f": "50 Taka (Front)",
    "100b": "100 Taka (Back)", "100f": "100 Taka (Front)",
    "200b": "200 Taka (Back)", "200f": "200 Taka (Front)",
    "500b": "500 Taka (Back)", "500f": "500 Taka (Front)",
    "1000b": "1000 Taka (Back)", "1000f": "1000 Taka (Front)",
}

app = FastAPI(
    title="Bangladeshi Taka Detection API",
    description="REST API for detecting Bangladeshi Taka banknotes using YOLOv11 object detection.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.getenv("MODEL_PATH", "model_weights/best.pt")
model = None


@app.on_event("startup")
def load_model():
    global model
    try:
        model = YOLO(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        model = None
        print(f"Warning: Could not load model from {MODEL_PATH}. Error: {e}")


@app.get("/")
def root():
    return {
        "message": "Bangladeshi Taka Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "predict_endpoint": "/predict",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accepts an image file (JPEG/PNG), runs YOLOv11 object detection,
    and returns detected denominations, confidence scores, and bounding boxes.
    """
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Model not loaded. Please check server logs.",
        )

    allowed_types = ["image/jpeg", "image/png", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. Only JPEG and PNG are supported.",
        )

    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded.")

        image = Image.open(io.BytesIO(contents)).convert("RGB")
        results = model.predict(image, conf=0.25)

        detections = []
        for result in results:
            for box in result.boxes:
                xyxy = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id]

                detections.append({
                    "denomination": DENOMINATION_MAP.get(class_name, class_name),
                    "class_code": class_name,
                    "confidence": round(float(box.conf[0]), 4),
                    "bounding_box": {
                        "xmin": round(xyxy[0], 2),
                        "ymin": round(xyxy[1], 2),
                        "xmax": round(xyxy[2], 2),
                        "ymax": round(xyxy[3], 2),
                    },
                })

        return JSONResponse(
            content={
                "status": "success",
                "total_detections": len(detections),
                "predictions": detections,
            },
            status_code=200,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}",
        )
