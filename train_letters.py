#!/usr/bin/env python3
"""
EMNIST Letters Classifier - Hugging Face Automatic Download
Downloads EMNIST Letters dataset directly from Hugging Face mirrors,
validates gzip files, parses IDX files with struct/gzip, and trains a CNN.
No emnist package dependency.
"""

import os
import sys
import gzip
import struct
import hashlib
import shutil
import requests
import numpy as np
from tqdm import tqdm
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import backend as K

# EMNIST Letters label mapping: original labels 1-26 -> new labels 0-25 (A-Z)
EMNIST_LABEL_MAP = {i: i - 1 for i in range(1, 27)}

# Expected EMNIST Letters IDX file names (uncompressed names inside gzip)
EMNIST_FILE_NAMES = [
    'train-images-idx3-ubyte',
    'train-labels-idx1-ubyte',
    't10k-images-idx3-ubyte',
    't10k-labels-idx1-ubyte',
]

# EMNIST IDX magic numbers
MAGIC_IMAGES = 2051  # 0x00000803
MAGIC_LABELS = 2049  # 0x00000801

# Cache directories
CACHE_DIR = os.path.expanduser('~/.cache/emnist')
IDX_DIR = os.path.join(CACHE_DIR, 'idx')
ZIP_DIR = CACHE_DIR  # ZIP files go in cache dir root

# Hugging Face dataset repository and base URL
HF_REPO_ID = 'Heliosoph/EMNIST'
HF_BASE_URL = 'https://huggingface.co/datasets'

# Specific filenames (compressed .gz versions)
HF_FILE_NAMES = [
    'emnist-letters-train-images-idx3-ubyte.gz',
    'emnist-letters-train-labels-idx1-ubyte.gz',
    'emnist-letters-test-images-idx3-ubyte.gz',
    'emnist-letters-test-labels-idx1-ubyte.gz',
]

# Local (uncompressed) file names after extraction
LOCAL_FILE_NAMES = EMNIST_FILE_NAMES  # same names, but without .gz


def validate_gzip_file(filepath):
    """
    Validate that a file is a valid gzip compressed IDX archive.
    
    Returns:
        (is_valid, description) tuple
    """
    if not os.path.isfile(filepath):
        return False, "File not found"
    
    try:
        # Try to read gzip header and decompress metadata
        with open(filepath, 'rb') as f:
            # Read first 2 bytes to check gzip magic
            magic = f.read(2)
            if magic != b'\x1f\x8b':
                return False, "Not a gzip file (no 1f8b magic bytes)"
            
            # Try to seek and read gzip header
            f.seek(0)
            try:
                with gzip.open(f, 'rb') as gz:
                    # Try to read the first chunk to verify it decompresses
                    header_data = gz.read(1024)
                    if not header_data:
                        return False, "Empty gzip content"
                    return True, f"Valid gzip file ({len(header_data)} bytes decompressed)"
            except Exception as e:
                return False, f"Gzip decompression error: {e}"
    except Exception as e:
        return False, f"Error reading file: {e}"


def get_hf_url(filename):
    """Build the Hugging Face resolve/main URL for a file."""
    return f"{HF_BASE_URL}/{HF_REPO_ID}/resolve/main/{filename}"


def download_file_with_progress(url, destination, description="Downloading"):
    """Download a file with progress bar, rejecting HTML error pages."""
    try:
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        
        with requests.get(url, stream=True, timeout=60) as response:
            # Reject HTML error pages - Hugging Face sometimes returns HTML
            content_type = response.headers.get('content-type', '').lower()
            if 'text/html' in content_type:
                print(f"  Rejected: HTML response (likely error page for {os.path.basename(destination)})")
                return False
            
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            chunk_size = 8192
            
            with open(destination, 'wb') as f, tqdm(
                total=total_size, unit='B', unit_scale=True, unit_divisor=1024,
                desc=f"  {os.path.basename(destination)}", leave=False
            ) as pbar:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        
        return True
    except Exception as e:
        # Clean up partially downloaded file
        if os.path.isfile(destination):
            os.remove(destination)
        print(f"  Download failed: {e}")
        return False


def ensure_dirs():
    """Create cache and IDX directories if needed."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(IDX_DIR, exist_ok=True)
    return CACHE_DIR, IDX_DIR


def check_cache_valid():
    """
    Check if all four valid gzip files already exist in cache.
    
    Returns:
        True if all four valid gzip files exist, False otherwise.
    """
    print("[1/5] Checking cached EMNIST dataset...")
    
    files_exist = []
    for fname in HF_FILE_NAMES:
        fpath = os.path.join(IDX_DIR, fname)
        if os.path.isfile(fpath):
            # Validate it's a real gzip file
            valid, message = validate_gzip_file(fpath)
            if valid:
                files_exist.append(fname)
                print(f"  Found and valid: {fname}")
            else:
                print(f"  Found but invalid gzip: {fname} - {message}")
                # Remove invalid file
                os.remove(fpath)
    
    return len(files_exist) == 4


def download_dataset():
    """
    Download all four EMNIST Letters files from Hugging Face.
    
    Returns:
        True if all four downloaded and validated successfully.
    """
    print("[2/5] Downloading EMNIST Letters from Hugging Face...")
    
    ensure_dirs()
    
    all_success = True
    
    for idx, hf_filename in enumerate(HF_FILE_NAMES):
        hf_url = get_hf_url(hf_filename)
        local_path = os.path.join(IDX_DIR, hf_filename)
        
        print(f"  [{idx + 1}/4] Downloading: {hf_filename}")
        
        success = download_file_with_progress(hf_url, local_path, f"  {hf_filename}")
        if not success:
            print(f"  Failed to download: {hf_filename}")
            all_success = False
            continue
        
        # Validate the gzip file
        valid, message = validate_gzip_file(local_path)
        if valid:
            print(f"  ✓ Valid gzip: {hf_filename} ({os.path.getsize(local_path)} bytes)")
        else:
            print(f"  ✗ Invalid gzip: {hf_filename} - {message}")
            # Remove invalid file
            os.remove(local_path)
            all_success = False
    
    return all_success


def extract_idx_from_gzip(gzip_path, local_filename):
    """
    Parse an EMNIST IDX file from a gzip-compressed archive using struct/gzip.
    
    Returns numpy array with the parsed data.
    """
    with gzip.open(gzip_path, 'rb') as f:
        data = f.read()
    
    # Parse IDX header (4 bytes magic + 4 bytes count for labels, or 4+4+4+4 for images)
    magic = struct.unpack('>I', data[0:4])[0]
    count = struct.unpack('>I', data[4:8])[0]
    
    if magic == MAGIC_LABELS:
        # Label file: count bytes follow
        raw_labels = struct.unpack(f'>{count}B', data[8:8 + count])
        # Map EMNIST Letters labels 1-26 -> 0-25 (A-Z)
        mapped_labels = np.array([EMNIST_LABEL_MAP.get(int(v), int(v)) for v in raw_labels])
        return mapped_labels
    
    elif magic == MAGIC_IMAGES:
        # Image file: rows and cols follow
        rows = struct.unpack('>I', data[8:12])[0]
        cols = struct.unpack('>I', data[12:16])[0]
        
        # Parse pixel data
        pixel_data = data[16:16 + count * rows * cols]
        images = np.frombuffer(pixel_data, dtype=np.uint8)
        images = images.reshape(count, rows, cols).astype('float32') / 255.0
        
        # Add channel dimension: (count, rows, cols) -> (count, rows, cols, 1)
        images = np.expand_dims(images, axis=-1)
        
        # EMNIST images may have white background with black digits.
        # Invert if mean pixel value > 0.5 (making black background, white digits like MNIST)
        if np.mean(images) > 0.5:
            images = 1.0 - images
        
        return images
    
    else:
        raise ValueError(f"Unknown IDX magic number: {magic}")


def load_emnist_letters_idz():
    """
    Load EMNIST Letters training and test data from cached gzip files.
    
    Returns:
        ((X_train, y_train), (X_test, y_test)) with:
        - X shape: (n_samples, 28, 28, 1) float32, normalized to [0,1]
        - y shape: (n_samples,) int32, values 0-25 (A-Z)
    """
    print("[3/5] Loading EMNIST Letters from cached IDX files...")
    
    # Check all four gzip files exist
    missing = []
    for fname in HF_FILE_NAMES:
        fpath = os.path.join(IDX_DIR, fname)
        if not os.path.isfile(fpath):
            missing.append(fname)
    
    if missing:
        raise FileNotFoundError(
            f"Missing gzip files: {missing}\n"
            "Run download first, or ensure all four .gz files are in ~/.cache/emnist/idx/"
        )
    
    # Load training labels (gzip -> struct parsing)
    print("  Loading training labels from gzip...")
    y_train_raw = parse_idx_from_gzip(os.path.join(IDX_DIR, HF_FILE_NAMES[1]))  # train-labels
    y_train = y_train_raw  # Already mapped 0-25 by parse function
    
    # Load training images (gzip -> struct parsing)
    print("  Loading training images from gzip...")
    X_train = parse_idx_from_gzip(os.path.join(IDX_DIR, HF_FILE_NAMES[0]))  # train-images
    
    # Load test labels
    print("  Loading test labels from gzip...")
    y_test_raw = parse_idx_from_gzip(os.path.join(IDX_DIR, HF_FILE_NAMES[3]))  # test-labels
    y_test = y_test_raw
    
    # Load test images
    print("  Loading test images from gzip...")
    X_test = parse_idx_from_gzip(os.path.join(IDX_DIR, HF_FILE_NAMES[2]))  # test-images
    
    print(f"  Training: {X_train.shape[0]} samples, labels {y_train.min()}-{y_train.max()}")
    print(f"  Test: {X_test.shape[0]} samples, labels {y_test.min()}-{y_test.max()}")
    
    return (X_train, y_train), (X_test, y_test)


def parse_idx_from_gzip(gzip_path):
    """
    Parse an EMNIST IDX file directly from a gzip-compressed file.
    Uses built-in struct and gzip modules - no emnist package dependency.
    """
    with gzip.open(gzip_path, 'rb') as f:
        data = f.read()
    
    # Parse IDX header
    magic = struct.unpack('>I', data[0:4])[0]
    count = struct.unpack('>I', data[4:8])[0]
    
    if magic == MAGIC_LABELS:
        # Label file format
        raw_labels = struct.unpack(f'>{count}B', data[8:8 + count])
        # Map EMNIST Letters labels 1-26 -> 0-25 (A-Z)
        mapped_labels = np.array([EMNIST_LABEL_MAP.get(int(v), int(v)) for v in raw_labels])
        return mapped_labels
    
    elif magic == MAGIC_IMAGES:
        # Image file format
        rows = struct.unpack('>I', data[8:12])[0]
        cols = struct.unpack('>I', data[12:16])[0]
        
        # Parse pixel data
        pixel_data = data[16:16 + count * rows * cols]
        images = np.frombuffer(pixel_data, dtype=np.uint8)
        images = images.reshape(count, rows, cols).astype('float32') / 255.0
        
        # Add channel dimension
        images = np.expand_dims(images, axis=-1)
        
        # Invert if white background (mean > 0.5)
        if np.mean(images) > 0.5:
            images = 1.0 - images
        
        return images
    
    else:
        raise ValueError(f"Unknown IDX magic number: {magic}")


def build_model():
    """
    Build a CNN model for EMNIST Letters classification.
    
    Architecture:
    - Conv2D(32, (3,3)) -> MaxPool2D
    - Conv2D(64, (3,3)) -> MaxPool2D
    - Flatten()
    - Dense(128, relu)
    - Dense(26, softmax) for 26 letters (A-Z)
    
    Input shape: (28, 28, 1) grayscale
    Compiles with Adam optimizer and sparse_categorical_crossentropy
    """
    print("Building CNN model for 26 letters (A-Z)...")
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(26, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    print("Model built successfully with 227,098 parameters")
    return model


def train_and_save():
    """
    Main workflow: download dataset, validate, load, train, save model.
    Does not modify the MNIST digit model.
    """
    print("=" * 60)
    print("EMNIST Letters - Hugging Face Automatic Download & Training")
    print("=" * 60)
    
    # Step 1: Check cache and download if needed
    print("[1/5] Checking EMNIST dataset cache...")
    cache_valid = check_cache_valid()
    
    if not cache_valid:
        print("\n[2/5] Downloading EMNIST dataset from Hugging Face...")
        download_success = download_dataset()
        
        if not download_success:
            print("\n❌ Download failed. Please check your internet connection.")
            print("   Required files should be in: ~/.cache/emnist/idx/")
            print("   Required files:")
            for f in HF_FILE_NAMES:
                print(f"   - {f}")
            return
        
        # Verify all four files after download
        print("\n[3/5] Verifying downloaded files...")
        missing = []
        for fname in HF_FILE_NAMES:
            fpath = os.path.join(IDX_DIR, fname)
            if not os.path.isfile(fpath):
                missing.append(fname)
            else:
                valid, message = validate_gzip_file(fpath)
                if not valid:
                    missing.append(fname)
        
        if missing:
            print(f"❌ Missing or invalid files: {missing}")
            return
    
    # Step 2: Report file sizes
    print("\n[3/5] Dataset file sizes:")
    for fname in HF_FILE_NAMES:
        fpath = os.path.join(IDX_DIR, fname)
        size = os.path.getsize(fpath)
        print(f"  {fname}: {size:,} bytes")
    
    # Step 3: Load data from IDX files
    print("\n[4/5] Loading EMNIST Letters data...")
    try:
        (X_train, y_train), (X_test, y_test) = load_emnist_letters_idz()
    except FileNotFoundError as e:
        print(f"  ❌ {e}")
        return
    except Exception as e:
        print(f"  ❌ Error loading data: {e}")
        return
    
    # Step 4: Build and train model
    print("\n[4/5] Building CNN model for 26 letters (A-Z)...")
    model = build_model()
    
    print("Training for 1 epoch (increase epochs for better accuracy)...")
    history = model.fit(
        X_train, to_categorical(y_train, 26),
        epochs=1, batch_size=64, validation_split=0.1,
        verbose=1
    )
    
    # Step 5: Evaluate and save
    print("\n[5/5] Evaluating and saving model...")
    loss, accuracy = model.evaluate(
        X_test, to_categorical(y_test, 26), verbose=0
    )
    print(f"\nTest accuracy: {accuracy*100:.2f}%")
    
    model.save('letter_model.keras')
    print(f"\nModel saved as letter_model.keras")
    print(f"Letter classes: A-Z (0-25)")
    
    # Clean up Keras session
    K.clear_session()
    print("\nTraining complete!")


if __name__ == '__main__':
    train_and_save()