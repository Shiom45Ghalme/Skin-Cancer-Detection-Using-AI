"""
Deep inspect: check h5 weight structure and try direct weight extraction.
"""
import h5py, numpy as np

MODEL_PATH = 'models/best_model.h5'

def list_h5_structure(f, indent=0):
    for key in f.keys():
        item = f[key]
        if isinstance(item, h5py.Dataset):
            print(' ' * indent + f'DATASET: {key} | shape={item.shape} | dtype={item.dtype}')
        elif isinstance(item, h5py.Group):
            print(' ' * indent + f'GROUP: {key}/')
            list_h5_structure(item, indent + 2)

with h5py.File(MODEL_PATH, 'r') as f:
    print("=== H5 File Top-Level Keys ===")
    for k in f.keys():
        print(f'  {k}')
    print()
    print("=== File Attributes ===")
    for k, v in f.attrs.items():
        if k != 'model_config':  # skip the long config
            print(f'  {k}: {v}')
    print()
    # Check if there are weight layers
    if 'model_weights' in f:
        print("=== model_weights structure ===")
        list_h5_structure(f['model_weights'], indent=2)
    elif 'layers' in f:
        print("=== layers structure ===")
        layers = f['layers']
        for layer_name in list(layers.keys())[:5]:  # first 5 only
            print(f'  Layer: {layer_name}')
