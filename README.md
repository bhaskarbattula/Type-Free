# Handwritten Text Recognizer

A Flask web app that recognizes handwritten digits, letters, words, spaces, punctuation, and multiple lines of text from an in-browser canvas.

| Model | Dataset | Classes | Purpose |
| --- | --- | --- | --- |
| `digit_model.keras` | MNIST | `0–9` | Digits mode |
| `text_model.keras` | EMNIST ByClass | `0–9`, `A–Z`, `a–z` | Text mode (primary) |
| `letter_model.keras` | EMNIST Letters | `A–Z` | Fallback when `text_model` is unavailable |

## Features

- Draw with mouse, touch, or stylus on a scrollable, auto-growing canvas.
- **Digits** and **Text & Letters** modes.
- Recognizes multi-character words, spaces, punctuation (`. , ! ? : ; ' " - _ =`), and multiple lines.
- Handles touching characters and improves letter case using glyph height.
- Touch two-finger canvas panning.
- Copy predicted text with one click.
- Per-character confidence chips.

## Project Structure

```
Hand-written-text/
├── app.py              # Flask app, preprocessing, segmentation, recognition, API
├── main.py             # Standalone OpenCV digit demo
├── train_model.py      # Trains digit_model.keras on MNIST
├── train_letters.py    # Downloads EMNIST Letters and trains letter_model.keras
├── train_text.py       # Downloads EMNIST ByClass and trains text_model.keras
├── digit_model.keras
├── letter_model.keras
├── text_model.keras
├── templates/index.html
├── requirements.txt
├── .gitignore
└── README.md
```

Model files are committed because the app needs them at runtime.

## Setup and Run

```bash
cd Hand-written-text
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`.

## Usage

1. Choose **Digits** or **Text & Letters**.
2. Draw on the canvas (two fingers pan on touch devices).
3. Press **Predict**, then **Copy text** if needed.
4. Press **Clear** to reset.

For text mode, leave natural gaps between words and draw punctuation smaller than letters. Multiple lines are joined by `\n`.

## API

### `POST /predict`

Request:

```json
{
  "image": "data:image/png;base64,<base64 PNG>",
  "mode": "letter"
}
```

`mode` is `"digit"` or `"letter"`. The image is a white-background canvas PNG as a data URL.

Example response for a rendered `"Hi"` (values and bounding boxes vary per drawing):

```json
{
  "predicted": "Hi",
  "confidence": 97.8,
  "probabilities": [
    {"label": "i", "probability": 96.4},
    {"label": "j", "probability": 3.6},
    {"label": "I", "probability": 0.0},
    {"label": "l", "probability": 0.0},
    {"label": "1", "probability": 0.0}
  ],
  "characters": [
    {
      "char": "H",
      "confidence": 99.2,
      "probabilities": [
        {"label": "H", "probability": 99.2},
        {"label": "h", "probability": 0.4},
        {"label": "M", "probability": 0.2},
        {"label": "N", "probability": 0.1},
        {"label": "A", "probability": 0.0}
      ],
      "bbox": [36, 139, 87, 199]
    },
    {
      "char": "i",
      "confidence": 96.4,
      "probabilities": [
        {"label": "i", "probability": 96.4},
        {"label": "j", "probability": 3.6},
        {"label": "I", "probability": 0.0},
        {"label": "l", "probability": 0.0},
        {"label": "1", "probability": 0.0}
      ],
      "bbox": [99, 136, 112, 199]
    }
  ],
  "char_type": "letter",
  "mode": "letter"
}
```

- `characters` has one entry per character; `predicted` joins them and may include spaces, newlines, digits, and punctuation.
- `probabilities` contains the top 5 values for the least-confident character.
- `bbox` is `[x0, y0, x1, y1]` in canvas pixels.
- In digit mode, `char_type` and `mode` are `"digit"`.

Errors:

| Status | Body |
| --- | --- |
| 400 | `{"error": "No image provided"}` |
| 400 | `{"error": "Invalid image encoding"}` |
| 400 | `{"error": "Could not decode image"}` |
| 400 | `{"error": "No drawing detected"}` |
| 500 | `{"error": "Prediction error: ..."}` |

## Models

- `digit_model.keras`: MNIST CNN — Conv(32) → Conv(64) → Dense(128) → Dense(10). Trained by `train_model.py` for 1 epoch.
- `letter_model.keras`: EMNIST Letters CNN — same style, Dense(26). Trained by `train_letters.py` for 1 epoch. Expects transposed EMNIST IDX orientation.
- `text_model.keras`: EMNIST ByClass CNN — Conv(32/64/96) → Dense(192) → Dropout(0.3) → Dense(62), 252,254 parameters. Trained by `train_text.py` (downloads the dataset to `~/.cache/emnist/idx/` if missing) for up to 10 epochs with balanced per-class sampling (4,000/class); best validation accuracy 80.2%. Held-out test: digits 89.4%, uppercase 85.2%, lowercase 63.0%.

## Known Limitations

- Single-character case is ambiguous: a lone `m` may be read as `M`, and `I`/`l`/`1` can be confused.
- Shape-similar classes such as `0`/`O`/`o`, `1`/`I`/`l`, `5`/`S`/`s`, and `2`/`Z`/`z` are prone to confusion; lowercase accuracy is lower than digits/uppercase.
- Punctuation detection relies on punctuation being written smaller than letters.
- At most 40 character boxes are processed per prediction.

## Deployment Notes

- `.gitignore` excludes `venv/`, Python caches, `.vscode/`, logs, and OS/editor files.
- Keep the `.keras` files tracked if deploying from Git; otherwise they won't be available at runtime.
- Vercel is not recommended for this app (TensorFlow + OpenCV size/cold-start limits, and gitignored models would be missing). Render, Railway, Fly.io, or Hugging Face Spaces are better options.

## Credits

Datasets: MNIST and EMNIST (Letters download via Hugging Face `Heliosoph/EMNIST`). Built with Flask, TensorFlow/Keras, OpenCV, and NumPy.
