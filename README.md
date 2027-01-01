# Handwritten Text Recognizer

A Flask web application that recognizes handwritten digits, letters, words, punctuation, and spaces from drawings on an in-browser canvas.

The app uses three Keras models:

| Model | Dataset | Classes | Used for |
| --- | --- | --- | --- |
| `digit_model.keras` | MNIST | `0–9` | Digits mode |
| `letter_model.keras` | EMNIST Letters | `A–Z` (uppercase only) | Legacy fallback when `text_model.keras` is unavailable |
| `text_model.keras` | EMNIST ByClass | `0–9`, `A–Z`, `a–z` (62 classes) | Text & Letters mode |

`text_model.keras` is the primary model for text mode. It adds lowercase letters, digits, spaces, and punctuation support.

---

## Features

- Draw on a canvas with mouse, touch, or stylus.
- Two modes: **Digits** and **Text & Letters**.
- Recognizes multi-character words and multiple lines of text.
- Geometric punctuation detection for `. , ! ? : ; ' " - _ =`.
- Space detection based on relative spacing between glyphs.
- Height-based case correction for mixed-case words.
- Segment touching characters with connected components and valley splitting.
- MNIST-style per-character normalization (crop, scale to 20×20, center by center of mass).
- Scrollable, auto-growing canvas (up to 1400×1000 initially, expands while drawing near edges).
- Touch two-finger panning on the canvas.
- Copy predicted text to clipboard.
- Per-character confidence chips and top-5 probabilities for the least-confident character.
- Friendly errors for empty canvas or invalid images.

---

## Project Structure

```
Hand-written-text/
├── app.py                  # Flask app: models, preprocessing, segmentation, recognition, API
├── main.py                 # Standalone OpenCV demo (train + draw Digit recognizer)
├── train_model.py          # Trains digit_model.keras on MNIST
├── train_letters.py        # Downloads EMNIST Letters and trains letter_model.keras
├── digit_model.keras       # Trained MNIST digit model (10 classes)
├── letter_model.keras      # Trained EMNIST Letters model (26 uppercase classes)
├── text_model.keras        # Trained EMNIST ByClass model (62 classes)
├── templates/
│   └── index.html          # Frontend UI, canvas logic, result rendering
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes venv, caches, editor/OS files
└── README.md
```

Notes:
- `text_model.keras` was trained with an EMNIST ByClass training script that lives outside this repository (`/tmp/opencode/train_text_model.py`); it is not required to run the app.
- Model files are committed to the repository because the app needs them at runtime. If you gitignore `*.keras`, deployments that build from Git (such as Vercel or Render) will not have the models and will fail.

---

## Requirements

- Python 3.10+ (tested with Python 3.12)
- Dependencies from `requirements.txt`:

```
numpy>=1.22.0
opencv-python-headless
tensorflow>=2.2.0
flask>=3.0.0
```

`train_letters.py` additionally imports `requests` and `tqdm` for downloading the EMNIST Letters dataset from Hugging Face.

---

## Setup and Run

```bash
cd Hand-written-text
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000` in a browser.

`app.py` loads `digit_model.keras`, `letter_model.keras`, and `text_model.keras` from the current working directory, so start the server from the project root.

---

## Using the App

1. Choose **Digits** or **Text & Letters**.
2. Draw on the canvas.
   - On touch devices, use two fingers to pan the canvas.
   - The canvas auto-scrolls while drawing near the viewport edges and grows automatically when drawing near the right/bottom edges.
3. Press **Predict**.
4. View the combined prediction, per-character confidence chips, and overall confidence.
5. Press **Copy text** to copy the predicted text.
6. Press **Clear** to erase the canvas and reset scrolling.

In **Text & Letters** mode, write words on a line with natural spacing for spaces, and draw punctuation marks smaller than letters. Multiple lines are supported; lines are returned joined by `\n`.

---

## Recognition Pipeline

All processing happens in `app.py`.

1. **Decode and threshold**
   - Base64 PNG is decoded to grayscale.
   - Colors are inverted so ink is white on a black background.
   - Pixels above 20 are treated as ink.

2. **Segmentation**
   - `cv2.connectedComponentsWithStats` finds ink components.
   - Components are grouped by horizontal overlap and vertical gap using union-find, so parts of glyphs such as `i` dots, `j` dots, and disconnected strokes stay together.
   - Wide boxes are split recursively at deep column-profile valleys (`_split_wide_box`). Valley and width constraints prevent splitting wide single letters such as `m` and `w`.
   - At most 40 character boxes are processed.

3. **Line grouping**
   - Boxes are grouped into lines by vertical overlap and ordered top-to-bottom, left-to-right (`_group_lines`).

4. **Punctuation**
   - Geometry-based heuristics (`_punctuation_char`, `_merge_punct_pairs`) detect:
     - `.` `,` from small glyphs at/near the baseline
     - `'` and `"` from tiny glyphs near the top
     - `-` and `_` from wide, thin glyphs
     - `!` and `?` from row-band structure
     - `:` and `;` from vertically stacked dots
     - `=` from two wide, thin stacked bars
     - Two adjacent single quotes are merged into `"`.
   - Punctuation entries use heuristic confidence values (100 for spaces, 95 for merged pairs, 92 for single punctuation) and are not sent to the neural network.

5. **Spaces**
   - The space threshold is `0.33 * median(glyph height)` for the line.
   - Gaps larger than the threshold insert a space character entry.

6. **Character recognition**
   - Each remaining crop is normalized like MNIST: crop to tight ink box, scale the longest side to 20 px, place in 28×28 using center-of-mass centering.
   - The normalized image is classified:
     - Text mode uses `text_model.keras` (no transposition; trained on upright EMNIST ByClass images).
     - Fallback uses `letter_model.keras` with input transposed (`transpose(0, 2, 1, 3)`), matching the raw EMNIST Letters orientation used by `train_letters.py`.

7. **Case correction**
   - When a line contains both tall and short glyphs, geometry refines the model's letter case:
     - x-height letters (`a c e m n o r s u v w x z`) are forced lowercase when short and uppercase when tall.
     - descender letters (`g j p q y`) are forced lowercase when they extend clearly below the baseline, otherwise uppercase.
     - `i`/`l`/`I`: dotted glyphs remain `i`; tall dotless vertical strokes become `l` inside a word and `I` if standalone.
   - This works around the inherent shape ambiguity between uppercase and lowercase forms in single-character training datasets.

8. **Response**
   - Characters are joined into `predicted`. Overall confidence is the mean of character confidences.
   - The weakest character contributes the top-5 probability list.

---

## API

### `GET /`

Renders the web UI.

### `POST /predict`

Request JSON:

```json
{
  "image": "data:image/png;base64,<base64 PNG>",
  "mode": "letter"
}
```

- `image`: canvas PNG as a data URL (white background, dark ink).
- `mode`: `"digit"` or `"letter"`.

Response JSON on success:

```json
{
  "predicted": "Hi, how are you?",
  "confidence": 85.9,
  "probabilities": [
    {"label": "o", "probability": 39.5},
    {"label": "O", "probability": 30.8},
    {"label": "0", "probability": 29.5},
    {"label": "D", "probability": 0.2},
    {"label": "a", "probability": 0.0}
  ],
  "characters": [
    {
      "char": "H",
      "confidence": 99.2,
      "probabilities": [ ... ],
      "bbox": [56, 239, 107, 299]
    }
  ],
  "char_type": "letter",
  "mode": "letter"
}
```

Notes:
- `characters` includes space (`" "`), newline (`"\n"`), and punctuation entries with bounding boxes.
- Space and newline entries have `confidence: 100.0` and empty `probabilities`.
- If `text_model.keras` is missing but `letter_model.keras` exists, text mode automatically falls back to the uppercase-only model.
- If neither text model is available, letter mode falls back to the digit model.

Error responses:

| Status | Body |
| --- | --- |
| 400 | `{"error": "No image provided"}` |
| 400 | `{"error": "Invalid image encoding"}` |
| 400 | `{"error": "Could not decode image"}` |
| 400 | `{"error": "No drawing detected"}` |
| 500 | `{"error": "Prediction error: ..."}` |

Example with Python:

```python
import base64
import requests

with open("canvas.png", "rb") as f:
    data_url = "data:image/png;base64," + base64.b64encode(f.read()).decode()

response = requests.post(
    "http://localhost:5000/predict",
    json={"image": data_url, "mode": "letter"},
    timeout=30,
)
print(response.json()["predicted"])
```

---

## Models and Training

### `digit_model.keras`

- Dataset: MNIST (`0–9`).
- Architecture: Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) → Dense(10 softmax).
- Training: `train_model.py` (1 epoch, batch size 64, validation split 0.1).
- Trained on MNIST only; expects MNIST-style normalized inputs (28×28, white ink on black, centered).

### `letter_model.keras`

- Dataset: EMNIST Letters (`A–Z`, 26 classes), downloaded from the `Heliosoph/EMNIST` Hugging Face repository and cached under `~/.cache/emnist/idx/`.
- Architecture: Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) → Dense(26 softmax).
- Training: `train_letters.py` (1 epoch, batch size 64, validation split 0.1).
- Trained on raw EMNIST IDX images (transposed orientation relative to upright drawings), so `app.py` transposes inputs before inference.
- Used only as a fallback when `text_model.keras` cannot be loaded.

### `text_model.keras`

- Dataset: EMNIST ByClass (62 classes: `0–9`, `A–Z`, `a–z`).
- Labels: `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz`.
- Training data: up to 4,000 samples per class sampled from the EMNIST ByClass training set; balanced per-class validation sample (100–500 per class).
- Images transposed to upright orientation for training (`transpose(0, 2, 1)`), so no transpose is needed at inference.
- Architecture:

```
Input(28, 28, 1)
Conv2D(32, 3, padding='same', activation='relu') → MaxPooling2D(2)
Conv2D(64, 3, padding='same', activation='relu') → MaxPooling2D(2)
Conv2D(96, 3, padding='same', activation='relu') → MaxPooling2D(2)
Flatten
Dense(192, activation='relu')
Dropout(0.3)
Dense(62, activation='softmax')
```

- Parameters: 252,254.
- Training: Adam (1e-3), sparse categorical cross-entropy, batch size 512, up to 10 epochs with early stopping and learning-rate reduction; training used a memory-efficient `tf.data` generator pipeline.
- Best epoch: 9 (validation accuracy 80.2%).
- Held-out test accuracy (500 samples per class):
  - Digits: 89.4%
  - Uppercase letters: 85.2%
  - Lowercase letters: 63.0%
  - Overall balanced: 76.9%

---

## Testing

The app was verified through Flask's `app.test_client()` using rendered text images (OpenCV fonts) covering:

- Normal font text: `Hello, world!`, `Hi, how are you?`, `WOW, I win!`, `I am a boy.`, `He said "Hi".`, `don't stop`, `a-b a_b`, `x = y`, `a: b; c`, `wait... what?!`, `you, we, me.`, `minimum`, `abc xyz`, `a b c`.
- Touching characters: `BHASKAR` (7 chars), `HELLO` (5 chars), `1234567890` (10 chars), `minimum` (7 chars), `world` (5 chars).
- Multiple lines: `Hello, world!\nHow are you?`, `BHASKAR\nabc xyz`.
- Digit mode: multi-digit inputs.
- API/UI checks: empty canvas returns 400, `GET /` returns 200, Python compiles with `py_compile`, and the frontend script passes `node --check`.

---

## Known Limitations

- Single-character case is inherently ambiguous: a lone `m` may be returned as `M`, and a lone vertical stroke may be returned as `I`/`l`. Case correction only applies to multi-glyph mixed-height lines.
- EMNIST ByClass has shape-identical or near-identical classes: `0`/`O`/`o`, `1`/`I`/`l`, `5`/`S`/`s`, `2`/`Z`/`z`, `9`/`g`/`q`. Lowercase test accuracy is lower than digits/uppercase.
- Punctuation heuristics depend on relative glyph geometry and work best when punctuation is written clearly smaller than letters.
- Very large or very close multi-line writing may merge lines during line grouping.
- Only the 40 leftmost/topmost boxes (after sorting) are processed.
- The bundled `letter_model.keras` and `digit_model.keras` are lightweight demo models trained for 1 epoch; accuracy is limited compared with fully trained models.

---

## Deployment Notes

- **Vercel**: not recommended for this app. Vercel builds from Git, so gitignored model files would be missing at runtime; additionally, TensorFlow + OpenCV exceed typical serverless size/cold-start constraints.
- **Recommended**: Render, Railway, Fly.io, or Hugging Face Spaces (Docker/Flask), or run locally.
- If deploying on a platform that builds from Git, keep the `.keras` model files tracked in Git (they are currently ~8.5 MB total).
- `.gitignore` excludes `venv/`, Python caches, `.vscode/`, logs, and OS/editor files.

---

## Credits and Datasets

- [MNIST](http://yann.lecun.com/exdb/mnist/) handwritten digits.
- [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) handwritten letters and ByClass characters.
- EMNIST Letters download mirror: Hugging Face `Heliosoph/EMNIST`.
- Built with Flask, TensorFlow/Keras, OpenCV, and NumPy.
