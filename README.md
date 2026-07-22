# Bangladeshi Taka Note Detection API

REST API for detecting Bangladeshi Taka banknotes using a YOLOv11 object detection model, served with FastAPI and containerized with Docker.

## Model

- **Architecture**: YOLOv11 Nano (yolo11n)
- **Training**: 25 epochs on 16,104 images (640x640)
- **Classes**: 18 (9 denominations x 2 sides: front/back)
- **Denominations**: 2, 5, 10, 20, 50, 100, 200, 500, 1000 Taka

## Project Structure

```
taka-detection-api/
├── app.py                  # FastAPI REST API server
├── inference.py            # Standalone CLI inference script
├── test_api.py             # Automated API test suite
├── requirements.txt        # Python dependencies
├── Dockerfile              # Multi-stage Docker build
├── .dockerignore           # Docker build exclusions
├── .gitignore              # Git exclusions
├── model_weights/
│   └── best.pt             # Trained YOLOv11 weights
├── test_images/            # Sample test images
└── README.md               # This file
```

## Quick Start

### 1. Local Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Standalone Inference

```bash
# Single image
python inference.py test_images/your_image.jpg

# With visualization saved
python inference.py test_images/your_image.jpg --save

# Custom confidence threshold
python inference.py test_images/your_image.jpg --conf 0.5
```

### 3. Run the API Server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

API documentation available at: `http://localhost:8000/docs`

### 4. Test the API

```bash
# Automated test suite
python test_api.py

# Manual test with curl
curl -X POST "http://localhost:8000/predict" \
  -F "file=@test_images/your_image.jpg"
```

## API Endpoints

| Method | Endpoint    | Description                     |
|--------|-------------|---------------------------------|
| GET    | `/`         | API info and available endpoints |
| GET    | `/health`   | Health check (model status)     |
| POST   | `/predict`  | Object detection on uploaded image |

### POST /predict

**Request**: Multipart form with an image file (JPEG/PNG).

**Response** (200 OK):
```json
{
  "status": "success",
  "total_detections": 2,
  "predictions": [
    {
      "denomination": "100 Taka (Front)",
      "class_code": "100f",
      "confidence": 0.9234,
      "bounding_box": {
        "xmin": 120.5,
        "ymin": 80.3,
        "xmax": 450.2,
        "ymax": 390.1
      }
    }
  ]
}
```

**Error Responses**:
- `400`: Invalid file type or empty file
- `500`: Model not loaded or processing error

## Docker

### Build the Image

```bash
docker build -t taka-detection-api .
```

### Run the Container

```bash
docker run -d -p 8000:8000 --name taka-api taka-detection-api
```

### Test Inside Docker

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -F "file=@test_images/your_image.jpg"
```

### Stop and Remove

```bash
docker stop taka-api
docker rm taka-api
```

## Environment Variables

| Variable      | Default                  | Description          |
|---------------|--------------------------|----------------------|
| `MODEL_PATH`  | `model_weights/best.pt`  | Path to model weights |

## Class Mapping

| Code   | Denomination         |
|--------|----------------------|
| 2b/2f  | 2 Taka (Back/Front)  |
| 5b/5f  | 5 Taka (Back/Front)  |
| 10b/10f| 10 Taka (Back/Front) |
| 20b/20f| 20 Taka (Back/Front) |
| 50b/50f| 50 Taka (Back/Front) |
| 100b/100f| 100 Taka (Back/Front) |
| 200b/200f| 200 Taka (Back/Front) |
| 500b/500f| 500 Taka (Back/Front) |
| 1000b/1000f| 1000 Taka (Back/Front) |
