import os
import sys
import json
import requests

API_URL = "http://localhost:8000/predict"
HEALTH_URL = "http://localhost:8000/health"
TEST_DIR = "test_images"


def test_health(base_url="http://localhost:8000"):
    print("=" * 60)
    print("TEST: Health Check")
    print("=" * 60)
    try:
        resp = requests.get(f"{base_url}/health", timeout=10)
        print(f"  Status Code : {resp.status_code}")
        print(f"  Response    : {json.dumps(resp.json(), indent=2)}")
        return resp.status_code == 200
    except requests.ConnectionError:
        print("  ERROR: Could not connect to API. Is the server running?")
        return False


def test_root(base_url="http://localhost:8000"):
    print("\n" + "=" * 60)
    print("TEST: Root Endpoint")
    print("=" * 60)
    try:
        resp = requests.get(f"{base_url}/", timeout=10)
        print(f"  Status Code : {resp.status_code}")
        print(f"  Response    : {json.dumps(resp.json(), indent=2)}")
        return resp.status_code == 200
    except requests.ConnectionError:
        print("  ERROR: Could not connect to API.")
        return False


def test_predict(image_path):
    print(f"\n{'=' * 60}")
    print(f"TEST: Predict - {os.path.basename(image_path)}")
    print(f"{'=' * 60}")

    if not os.path.exists(image_path):
        print(f"  ERROR: File not found: {image_path}")
        return False

    with open(image_path, "rb") as f:
        files = {"file": (os.path.basename(image_path), f, "image/jpeg")}
        try:
            resp = requests.post(API_URL, files=files, timeout=30)
            print(f"  Status Code : {resp.status_code}")
            data = resp.json()
            print(f"  Response    : {json.dumps(data, indent=2)}")

            if resp.status_code == 200:
                preds = data.get("predictions", [])
                print(f"  Detections  : {len(preds)}")
                for p in preds:
                    print(f"    - {p['denomination']} ({p['confidence']:.2%})")
                return True
            return False
        except requests.ConnectionError:
            print("  ERROR: Could not connect to API.")
            return False


def test_invalid_file():
    print(f"\n{'=' * 60}")
    print("TEST: Invalid File Type (should return 400)")
    print(f"{'=' * 60}")
    try:
        files = {"file": ("test.txt", b"not an image", "text/plain")}
        resp = requests.post(API_URL, files=files, timeout=10)
        print(f"  Status Code : {resp.status_code}")
        print(f"  Response    : {json.dumps(resp.json(), indent=2)}")
        return resp.status_code == 400
    except requests.ConnectionError:
        print("  ERROR: Could not connect to API.")
        return False


def test_empty_file():
    print(f"\n{'=' * 60}")
    print("TEST: Empty File (should return 400)")
    print(f"{'=' * 60}")
    try:
        files = {"file": ("empty.jpg", b"", "image/jpeg")}
        resp = requests.post(API_URL, files=files, timeout=10)
        print(f"  Status Code : {resp.status_code}")
        print(f"  Response    : {json.dumps(resp.json(), indent=2)}")
        return resp.status_code == 400
    except requests.ConnectionError:
        print("  ERROR: Could not connect to API.")
        return False


def main():
    print("Bangladeshi Taka Detection API - Test Suite")
    print("=" * 60)

    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    global API_URL, HEALTH_URL
    API_URL = f"{base_url}/predict"
    HEALTH_URL = f"{base_url}/health"

    results = {}

    results["health"] = test_health(base_url)
    results["root"] = test_root(base_url)
    results["invalid_file"] = test_invalid_file()
    results["empty_file"] = test_empty_file()

    if os.path.isdir(TEST_DIR):
        images = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        for img in images:
            key = f"predict_{img[:20]}"
            results[key] = test_predict(os.path.join(TEST_DIR, img))
    else:
        print(f"\nWARN: {TEST_DIR}/ directory not found. Skipping image tests.")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    for test, result in results.items():
        status = "PASS" if result else "FAIL"
        print(f"  [{status}] {test}")
    print(f"\n  {passed}/{total} tests passed")


if __name__ == "__main__":
    main()
