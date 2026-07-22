import argparse
import os
import sys
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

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

COLORS = [
    "#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF",
    "#00FFFF", "#FF8800", "#88FF00", "#0088FF", "#FF0088",
]


def get_denomination(class_name):
    return DENOMINATION_MAP.get(class_name, class_name)


def run_inference(image_path, model_path="model_weights/best.pt", conf=0.25, save_vis=False):
    """
    Loads a trained YOLOv11 model, runs inference on a single image,
    and prints detected classes, confidence scores, and bounding boxes.
    Optionally saves a visualization image.
    """
    if not os.path.exists(image_path):
        print(f"Error: Image not found at '{image_path}'")
        sys.exit(1)

    if not os.path.exists(model_path):
        print(f"Error: Model weights not found at '{model_path}'")
        sys.exit(1)

    print(f"Loading model from {model_path}...")
    model = YOLO(model_path)
    print(f"Model loaded. Classes: {model.names}")

    print(f"\nRunning inference on '{image_path}' (conf={conf})...")
    results = model.predict(image_path, conf=conf)

    all_detections = []

    for result in results:
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img)

        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]
            conf_score = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            denomination = get_denomination(class_name)

            detection = {
                "denomination": denomination,
                "class_code": class_name,
                "confidence": round(conf_score, 4),
                "bounding_box": {
                    "xmin": round(xyxy[0], 2),
                    "ymin": round(xyxy[1], 2),
                    "xmax": round(xyxy[2], 2),
                    "ymax": round(xyxy[3], 2),
                },
            }
            all_detections.append(detection)

            color = COLORS[i % len(COLORS)]
            draw.rectangle(xyxy, outline=color, width=3)
            label = f"{denomination} ({conf_score:.2%})"
            draw.text((xyxy[0], xyxy[1] - 15), label, fill=color)

            print(f"  Detection #{i + 1}:")
            print(f"    Denomination : {denomination}")
            print(f"    Class Code   : {class_name}")
            print(f"    Confidence   : {conf_score:.4f}")
            print(f"    Bounding Box : xmin={xyxy[0]:.2f}, ymin={xyxy[1]:.2f}, xmax={xyxy[2]:.2f}, ymax={xyxy[3]:.2f}")
            print()

        if save_vis:
            base, ext = os.path.splitext(image_path)
            output_path = f"{base}_result{ext}"
            img.save(output_path)
            print(f"  Visualization saved to: {output_path}")

    if not all_detections:
        print("  No objects detected.")

    print(f"Total detections: {len(all_detections)}")
    return all_detections


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv11 Taka Note Detection - Inference Script")
    parser.add_argument("image", nargs="?", default=None, help="Path to input image")
    parser.add_argument("--model", default="model_weights/best.pt", help="Path to model weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--save", action="store_true", help="Save visualization image")
    args = parser.parse_args()

    if args.image is None:
        test_dir = "test_images"
        if os.path.isdir(test_dir):
            images = [f for f in os.listdir(test_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            if images:
                args.image = os.path.join(test_dir, images[0])
                print(f"No image specified. Using first test image: {args.image}")
            else:
                print("No images found in test_images/. Please provide an image path.")
                sys.exit(1)
        else:
            print("No image specified and test_images/ directory not found.")
            sys.exit(1)

    run_inference(args.image, model_path=args.model, conf=args.conf, save_vis=args.save)
