"""
Live test: Check if predict endpoint correctly classifies:
1. A solid-color dummy image (like a plain red block) → should be Non-Cancerous
2. A skin-tone textured image → should produce cancer classification
"""
import requests
import numpy as np
from PIL import Image
import io

BASE_URL = "http://localhost:5000"


def make_image_bytes(mode="random"):
    """Create a test image in memory."""
    if mode == "random_color":
        # Solid bright red image (clearly not a skin lesion)
        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        arr[:, :, 0] = 220  # red
        arr[:, :, 1] = 50
        arr[:, :, 2] = 50
    elif mode == "noise":
        # Pure random noise (clearly not a skin lesion)
        arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    elif mode == "skin_tone":
        # Skin-tone brownish image with slight texture variation
        arr = np.ones((224, 224, 3), dtype=np.uint8) * np.array([180, 120, 90], dtype=np.uint8)
        noise = np.random.randint(-20, 20, (224, 224, 3))
        arr = np.clip(arr.astype(int) + noise, 0, 255).astype(np.uint8)
    
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    buf.seek(0)
    return buf


def test_image(name, mode):
    img_bytes = make_image_bytes(mode)
    files = {'file': (f'{mode}.jpg', img_bytes, 'image/jpeg')}
    resp = requests.post(f"{BASE_URL}/predict", files=files)
    data = resp.json()
    
    print(f"\n{'='*50}")
    print(f"TEST: {name}")
    print(f"{'='*50}")
    if 'error' in data:
        print(f"  ERROR: {data['error']}")
        return
    print(f"  Predicted:      {data['predicted_class']}")
    print(f"  Confidence:     {data['confidence']}%")
    print(f"  Entropy:        {data.get('entropy', 'N/A')}")
    print(f"  Non-Cancerous:  {data['is_non_cancerous']}")
    print(f"  Top 3 classes:")
    sorted_probs = sorted(data['all_probabilities'].items(), key=lambda x: -x[1])
    for cls, prob in sorted_probs[:3]:
        print(f"    {cls}: {prob}%")


print("Testing Skin Cancer Detection API...")
print("(Server must be running at http://localhost:5000)\n")

test_image("RANDOM NOISE IMAGE (should be Non-Cancerous)", "noise")
test_image("SOLID RED IMAGE (should be Non-Cancerous)", "random_color") 
test_image("SKIN-TONE IMAGE (may classify as cancer type)", "skin_tone")

print("\n\nDone.")
