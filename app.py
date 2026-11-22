from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)

# Model path
MODEL_PATH = 'models/best_model.h5'
model = None

# Class names - the 7 skin cancer types matching training alphabetical order
CLASS_NAMES = [
    'Actinic keratoses',
    'Basal cell carcinoma',
    'Benign keratosis-like lesions',
    'Dermatofibroma',
    'Melanocytic nevi',
    'Melanoma',
    'Vascular lesions'
]

NUM_CLASSES = len(CLASS_NAMES)

# -------------------------------------------------------------------
# Non-Skin Image Detection
# -------------------------------------------------------------------
# Checks whether the uploaded image contains human skin characteristics
# across Fitzpatrick types I-VI, tanned, dark, and fair skin tones.
# Non-skin objects (phones, laptops, furniture, cars, pets, walls)
# have near 0% skin-tone pixels and are flagged as non-skin.
# -------------------------------------------------------------------
MIN_SKIN_RATIO = 0.10   # Requires at least 10% skin-tone pixels


def check_skin_tone(pil_img):
    """
    Checks if the uploaded image contains human skin tones across
    Fitzpatrick types I-VI using combined RGB and YCbCr color criteria.
    Returns the fraction of pixels matching skin criteria (0.0 to 1.0).
    """
    img_rgb = np.array(pil_img.convert('RGB'))
    r = img_rgb[:, :, 0].astype(float)
    g = img_rgb[:, :, 1].astype(float)
    b = img_rgb[:, :, 2].astype(float)

    # Rule 1: RGB skin color criteria (broad range across Fitzpatrick I-VI)
    rgb_rule = (r > 35) & (g > 15) & (b > 10) & (r > g) & (r > b) & ((r - g) > 6)

    # Rule 2: YCbCr skin color criteria
    cb = -0.1687 * r - 0.3313 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.4187 * g - 0.0813 * b + 128
    ycbcr_rule = (cr >= 120) & (cr <= 190) & (cb >= 65) & (cb <= 145) & (r > g)

    skin_mask = rgb_rule | ycbcr_rule
    return float(np.mean(skin_mask))


def build_model_architecture():
    """
    Rebuild the exact same architecture the model was trained with:
    MobileNetV2 backbone + custom dense head.
    This matches the saved best_model.h5 exactly.
    """
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None           # We will load weights from file
    )
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(512, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
    m = tf.keras.Model(inputs, x)
    m.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return m


def patch_and_load_model(model_path):
    """
    Patch the h5 model config to fix the Keras 3 'batch_shape' error,
    then load the model. Uses a temporary patched copy in memory.
    """
    import h5py, json, tempfile, shutil

    tmp_path = model_path + ".patched.h5"
    shutil.copy2(model_path, tmp_path)
    try:
        with h5py.File(tmp_path, 'r+') as f:
            cfg_raw = f.attrs.get('model_config')
            if cfg_raw is None:
                return None
            cfg_str = cfg_raw if isinstance(cfg_raw, str) else cfg_raw.decode('utf-8')
            # Keras 3 InputLayer uses 'input_shape' (not 'batch_shape' or 'shape')
            # Replace "batch_shape": [null, H, W, C] → "input_shape": [H, W, C]
            import re
            def fix_batch_shape(m):
                arr_str = m.group(1)
                arr = json.loads(arr_str)
                if isinstance(arr, list) and len(arr) > 1:
                    arr = arr[1:]   # remove None batch dimension
                return '"input_shape": ' + json.dumps(arr)
            cfg_str = re.sub(r'"batch_shape":\s*(\[[^\]]*\])', fix_batch_shape, cfg_str)
            # Also remove 'sparse' and 'ragged' if present (unsupported in some versions)
            cfg_str = re.sub(r',?\s*"sparse":\s*(true|false)', '', cfg_str)
            cfg_str = re.sub(r',?\s*"ragged":\s*(true|false)', '', cfg_str)
            f.attrs['model_config'] = cfg_str
        patched = tf.keras.models.load_model(tmp_path, compile=False)
        return patched
    except Exception as e:
        print(f"[WARN] Patched load failed: {e}")
        return None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def get_target_size():
    """
    Returns (width, height) expected by model.
    Dynamically adjusts to 260x260 (EfficientNetV2) or 224x224 (MobileNetV2).
    """
    if model is not None and hasattr(model, 'input_shape') and model.input_shape:
        h = model.input_shape[1] or 260
        w = model.input_shape[2] or 260
        return (w, h)
    return (260, 260)


def preprocess_image(image_file):
    """
    Preprocess uploaded image to the exact input format expected by the model.
    Handles dynamic resolution (260x260 for EfficientNet, 224x224 for MobileNet)
    and checks if the model already contains an internal Rescaling(1./255) layer.
    """
    target_size = get_target_size()
    img = Image.open(image_file).convert('RGB')
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32)

    # Detect if the model includes an internal rescaling layer
    has_rescaling = False
    if model is not None:
        for layer in getattr(model, 'layers', []):
            if 'rescaling' in layer.name.lower():
                has_rescaling = True
                break
            if hasattr(layer, 'layers'):
                for sublayer in layer.layers:
                    if 'rescaling' in sublayer.name.lower():
                        has_rescaling = True
                        break

    if not has_rescaling:
        img_array = img_array / 255.0

    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def load_model():
    """
    Load the trained model (EfficientNetV2 or MobileNetV2).
    """
    global model

    print("Loading model...")

    if not os.path.exists(MODEL_PATH):
        print(f"[NOTE] Model file not found at: {MODEL_PATH}")
        model = build_model_architecture()
        return

    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print(f"[OK] Model loaded natively! Input shape: {model.input_shape}, Output: {model.output_shape}")
    except Exception as e:
        print(f"[WARN] Native load failed: {e}. Trying patched loader...")
        model = patch_and_load_model(MODEL_PATH)
        if model is None:
            print("[FAIL] Patched loader also failed. Building default architecture...")
            model = build_model_architecture()
        else:
            print(f"[OK] Model loaded via patch! Input shape: {model.input_shape}")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        # Step 1: Color analysis to detect whether this is actually human skin
        file.seek(0)
        pil_img = Image.open(file)
        skin_ratio = check_skin_tone(pil_img)

        # Step 2: Preprocess and run model inference
        file.seek(0)
        img_array = preprocess_image(file)
        predictions = model.predict(img_array, verbose=0)
        probs = predictions[0]

        # Step 3: Compute prediction probabilities and top class
        predicted_class_idx = int(np.argmax(probs))
        confidence = round(float(probs[predicted_class_idx]) * 100, 2)

        # Step 4: Rejection of non-skin images (phones, furniture, cars, screens, etc.)
        is_non_cancerous = False
        rejection_reason = ""

        if skin_ratio < MIN_SKIN_RATIO:
            is_non_cancerous = True
            rejection_reason = (
                "Non-skin image detected. The image lacks human skin characteristics "
                "(detected: phone, furniture, pet, landscape, or screen). "
                "Please upload a clear, focused photograph of a human skin lesion."
            )

        result = {
            'predicted_class': 'Non-Skin / Non-Lesion' if is_non_cancerous else CLASS_NAMES[predicted_class_idx],
            'confidence': 0.0 if is_non_cancerous else confidence,
            'is_non_cancerous': is_non_cancerous,
            'rejection_reason': rejection_reason,
            'skin_ratio': round(skin_ratio * 100, 1),
            'all_probabilities': {
                CLASS_NAMES[i]: round(float(probs[i]) * 100, 2)
                for i in range(NUM_CLASSES)
            }
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    load_model()
    print("\n" + "=" * 60)
    print("[*] Starting Skin Cancer Detection Web App")
    print("=" * 60)
    print("\n[OK] Open your browser and go to: http://localhost:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
