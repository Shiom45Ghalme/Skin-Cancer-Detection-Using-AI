"""Test script to verify model loading with the patched approach."""
import tensorflow as tf
import numpy as np
import h5py, json, re, os, shutil

MODEL_PATH = 'models/best_model.h5'


def patch_and_load_model(model_path):
    tmp_path = model_path + '.patched.h5'
    shutil.copy2(model_path, tmp_path)
    try:
        with h5py.File(tmp_path, 'r+') as f:
            cfg_raw = f.attrs.get('model_config')
            cfg_str = cfg_raw if isinstance(cfg_raw, str) else cfg_raw.decode('utf-8')

            # Keras 3 InputLayer accepts 'input_shape', not 'batch_shape'
            def fix_batch_shape(m):
                arr = json.loads(m.group(1))
                if isinstance(arr, list) and len(arr) > 1:
                    arr = arr[1:]   # strip batch dim
                return '"input_shape": ' + json.dumps(arr)

            cfg_str = re.sub(r'"batch_shape":\s*(\[[^\]]*\])', fix_batch_shape, cfg_str)
            cfg_str = re.sub(r',?\s*"sparse":\s*(true|false)', '', cfg_str)
            cfg_str = re.sub(r',?\s*"ragged":\s*(true|false)', '', cfg_str)
            f.attrs['model_config'] = cfg_str

        m = tf.keras.models.load_model(tmp_path, compile=False)
        print('[OK] Patched model loaded! Output shape:', m.output_shape)
        return m
    except Exception as e:
        print('[FAIL] Patched load error:', e)
        return None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


result = patch_and_load_model(MODEL_PATH)
if result:
    # Quick test prediction
    dummy = np.random.rand(1, 224, 224, 3).astype('float32')
    preds = result.predict(dummy, verbose=0)
    print('Test prediction sum (should be ~1.0):', preds[0].sum())
    print('Top class confidence:', preds[0].max() * 100, '%')
