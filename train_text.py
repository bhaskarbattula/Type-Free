import gc
import gzip
import math
import os
import time
import urllib.request

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

IDX_DIR = os.path.expanduser('~/.cache/emnist/idx')
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'text_model.keras')
HF_BASE_URL = 'https://huggingface.co/datasets/Heliosoph/EMNIST/resolve/main/'
DATA_FILES = [
    'emnist-byclass-train-images-idx3-ubyte.gz',
    'emnist-byclass-train-labels-idx1-ubyte.gz',
    'emnist-byclass-test-images-idx3-ubyte.gz',
    'emnist-byclass-test-labels-idx1-ubyte.gz',
]
LABELS = list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')


def ensure_data():
    os.makedirs(IDX_DIR, exist_ok=True)
    for name in DATA_FILES:
        path = os.path.join(IDX_DIR, name)
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            continue
        print(f'Downloading {name}...', flush=True)
        urllib.request.urlretrieve(HF_BASE_URL + name, path)


def load_img(path):
    with gzip.open(path, 'rb') as f:
        d = f.read()
    n = int.from_bytes(d[4:8], 'big')
    r = int.from_bytes(d[8:12], 'big')
    c = int.from_bytes(d[12:16], 'big')
    return np.frombuffer(d[16:], dtype=np.uint8).reshape(n, r, c).copy()


def load_lbl(path):
    with gzip.open(path, 'rb') as f:
        d = f.read()
    return np.frombuffer(d[8:], dtype=np.uint8).copy()


def main():
    ensure_data()
    t0 = time.time()
    train_img = os.path.join(IDX_DIR, 'emnist-byclass-train-images-idx3-ubyte.gz')
    train_lbl = os.path.join(IDX_DIR, 'emnist-byclass-train-labels-idx1-ubyte.gz')
    test_img = os.path.join(IDX_DIR, 'emnist-byclass-test-images-idx3-ubyte.gz')
    test_lbl = os.path.join(IDX_DIR, 'emnist-byclass-test-labels-idx1-ubyte.gz')

    Xtr = load_img(train_img).transpose(0, 2, 1)
    ytr = load_lbl(train_lbl)

    rng = np.random.default_rng(42)
    cap = 4000
    sel_tr, sel_val = [], []
    for cls in range(len(LABELS)):
        ids = np.where(ytr == cls)[0]
        rng.shuffle(ids)
        n_val = min(max(100, len(ids) // 10), 500, len(ids) // 2)
        sel_val.append(ids[:n_val])
        sel_tr.append(ids[n_val:n_val + cap])

    tr_ids = np.concatenate(sel_tr)
    val_ids = np.concatenate(sel_val)
    Xtr_s = Xtr[tr_ids]
    ytr_s = ytr[tr_ids]
    Xval = Xtr[val_ids]
    yval = ytr[val_ids]
    del Xtr, ytr
    gc.collect()
    print(f'sampled train={Xtr_s.shape} val={Xval.shape} in {time.time() - t0:.1f}s', flush=True)

    batch = 512
    gen_rng = np.random.default_rng(7)

    def train_gen():
        n = len(Xtr_s)
        idxs = np.arange(n)
        while True:
            gen_rng.shuffle(idxs)
            for start in range(0, n, batch):
                b = idxs[start:start + batch]
                xb = Xtr_s[b].astype('float32') / 255.0
                yield xb[..., None], ytr_s[b]

    def val_gen():
        n = len(Xval)
        for start in range(0, n, batch):
            b = np.arange(start, min(start + batch, n))
            xb = Xval[b].astype('float32') / 255.0
            yield xb[..., None], yval[b]

    out_sig = (
        tf.TensorSpec(shape=(None, 28, 28, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(None,), dtype=tf.uint8),
    )
    train_ds = tf.data.Dataset.from_generator(train_gen, output_signature=out_sig)
    val_ds = tf.data.Dataset.from_generator(val_gen, output_signature=out_sig)
    steps_train = math.ceil(len(Xtr_s) / batch)
    steps_val = math.ceil(len(Xval) / batch)

    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Conv2D(96, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(192, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(len(LABELS), activation='softmax'),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )

    ckpt = callbacks.ModelCheckpoint(
        MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
    early_stop = callbacks.EarlyStopping(
        monitor='val_accuracy', patience=2, restore_best_weights=True, verbose=1)
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=1, min_lr=1e-4, verbose=1)

    t = time.time()
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        steps_per_epoch=steps_train,
        validation_steps=steps_val,
        callbacks=[ckpt, early_stop, reduce_lr],
        verbose=2,
    )
    print(f'training time: {time.time() - t:.1f}s', flush=True)
    print(f'model saved to {MODEL_PATH}', flush=True)

    Xte = load_img(test_img).transpose(0, 2, 1)
    yte = load_lbl(test_lbl)
    groups = {'digits': (0, 10), 'upper': (10, 36), 'lower': (36, 62)}
    for name, (a, b) in groups.items():
        ids = np.concatenate([np.where(yte == c)[0][:500] for c in range(a, b)])
        x = Xte[ids].astype('float32') / 255.0
        pred = model.predict(x[..., None], batch_size=512, verbose=0).argmax(axis=1)
        print(f'{name} test acc: {(pred == yte[ids]).mean() * 100:.1f}%', flush=True)


if __name__ == '__main__':
    main()
