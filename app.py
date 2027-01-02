import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
import base64
import os

app = Flask(__name__)

# Load pre-trained MNIST digit model
from tensorflow.keras.models import load_model
digit_model = load_model('digit_model.keras')
digit_trained = True

# Try to load EMNIST letter model (fallback, uppercase only)
letter_model = None
letter_trained = os.path.exists('letter_model.keras')
if letter_trained:
    try:
        letter_model = load_model('letter_model.keras')
    except Exception as e:
        print(f"Warning: could not load letter_model.keras: {e}")
        letter_trained = False
        letter_model = None

# Extended model: EMNIST ByClass (digits + uppercase + lowercase)
text_model = None
text_trained = os.path.exists('text_model.keras')
if text_trained:
    try:
        text_model = load_model('text_model.keras')
    except Exception as e:
        print(f"Warning: could not load text_model.keras: {e}")
        text_trained = False
        text_model = None

# Class labels
digit_labels = [str(i) for i in range(10)]
letter_labels = [chr(i + ord('A')) for i in range(26)]
text_labels = list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')

@app.route('/')
def index():
    return render_template('index.html', 
                         digit_trained=digit_trained, 
                         letter_trained=letter_trained)

def _predict_with_model(model, img, labels):
    pred = model.predict(img, verbose=0)
    class_idx = int(np.argmax(pred))
    confidence = float(np.max(pred) * 100)

    predicted = labels[class_idx] if class_idx < len(labels) else '?'

    prob_list = []
    for i, p in enumerate(pred[0]):
        label = labels[i] if i < len(labels) else '?'
        prob_list.append({'label': label, 'probability': float(p * 100)})
    prob_list.sort(key=lambda x: x['probability'], reverse=True)

    return predicted, confidence, prob_list[:5]


def _normalize_char(binary_crop):
    """Normalize a single character like MNIST: fit into 20x20 and center."""
    h, w = binary_crop.shape[:2]
    if h == 0 or w == 0:
        return None

    scale = 20.0 / max(h, w)
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    resized = cv2.resize(binary_crop, (nw, nh), interpolation=cv2.INTER_AREA)

    out = np.zeros((28, 28), dtype=np.uint8)
    moments = cv2.moments(resized)
    if moments['m00'] > 0:
        cx = moments['m10'] / moments['m00']
        cy = moments['m01'] / moments['m00']
    else:
        cx, cy = nw / 2.0, nh / 2.0

    ox = int(round(14 - cx))
    oy = int(round(14 - cy))
    ox = max(0, min(28 - nw, ox))
    oy = max(0, min(28 - nh, oy))
    out[oy:oy + nh, ox:ox + nw] = resized
    return out


def _tight_box(ink_u8, x0, y0, x1, y1):
    sub = ink_u8[y0:y1 + 1, x0:x1 + 1]
    if sub.size == 0 or int(sub.sum()) < 8:
        return None
    cols = np.where(sub.any(axis=0))[0]
    rows = np.where(sub.any(axis=1))[0]
    if cols.size == 0 or rows.size == 0:
        return None
    return (
        x0 + int(cols[0]),
        y0 + int(rows[0]),
        x0 + int(cols[-1]),
        y0 + int(rows[-1]),
    )


def _split_wide_box(ink_u8, box, max_aspect, depth=0):
    """Split a too-wide box at column-profile valleys to separate touching glyphs."""
    x0, y0, x1, y1 = box
    w = x1 - x0 + 1
    h = y1 - y0 + 1
    if depth >= 8 or w <= max_aspect * h:
        return [box]

    band = ink_u8[y0:y1 + 1, x0:x1 + 1]
    profile = band.sum(axis=0).astype(np.float32)
    k = max(1, int(round(h * 0.06)))
    if k > 1 and w > k * 2:
        smooth = np.convolve(profile, np.ones(k, dtype=np.float32) / k, mode='same')
    else:
        smooth = profile
    peak = float(smooth.max())
    if peak <= 0:
        return [box]

    lo = max(1, int(w * 0.12))
    hi = min(w - 2, int(w * 0.88))
    if hi <= lo:
        return [box]

    min_part = 0.5 * h
    candidates = []
    for rel in range(lo, hi + 1):
        if rel < 0.38 * w or rel > 0.62 * w:
            continue
        if rel < min_part or (w - rel) < min_part:
            continue
        val = float(smooth[rel])
        if val <= smooth[rel - 1] and val <= smooth[rel + 1]:
            candidates.append((val, rel))
    if not candidates:
        return [box]
    valley, rel = min(candidates)
    if valley > 0.42 * peak:
        return [box]

    left = _tight_box(ink_u8, x0, y0, x0 + rel - 1, y1)
    right = _tight_box(ink_u8, x0 + rel, y0, x1, y1)
    if left is None or right is None:
        return [box]

    result = []
    result.extend(_split_wide_box(ink_u8, left, max_aspect, depth + 1))
    result.extend(_split_wide_box(ink_u8, right, max_aspect, depth + 1))
    return result or [box]


def _segment_characters(binary_ink, max_aspect=1.3):
    """Split ink mask into left-to-right character boxes."""
    ink_u8 = (binary_ink > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ink_u8, connectivity=8)

    components = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if int(area) < 8:
            continue
        components.append([int(x), int(y), int(x + w - 1), int(y + h - 1)])
    if not components:
        return []

    parent = list(range(len(components)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Group components that belong to the same glyph (e.g. the dot and stem of
    # "i", or disconnected strokes of "4"/"5") based on horizontal overlap.
    for i in range(len(components)):
        ax0, ay0, ax1, ay1 = components[i]
        aw = ax1 - ax0 + 1
        ah = ay1 - ay0 + 1
        for j in range(i + 1, len(components)):
            bx0, by0, bx1, by1 = components[j]
            bw = bx1 - bx0 + 1
            bh = by1 - by0 + 1
            overlap = min(ax1, bx1) - max(ax0, bx0) + 1
            if overlap < 0.2 * min(aw, bw):
                continue
            vgap = max(0, max(ay0, by0) - min(ay1, by1) - 1)
            if vgap <= 0.6 * max(ah, bh):
                union(i, j)

    groups = {}
    for i, comp in enumerate(components):
        groups.setdefault(find(i), []).append(comp)

    boxes = []
    for group in groups.values():
        x0 = min(c[0] for c in group)
        y0 = min(c[1] for c in group)
        x1 = max(c[2] for c in group)
        y1 = max(c[3] for c in group)
        tight = _tight_box(ink_u8, x0, y0, x1, y1)
        if tight is None:
            continue
        boxes.extend(_split_wide_box(ink_u8, tight, max_aspect))

    boxes.sort(key=lambda b: (b[0], b[1]))
    return boxes


def _row_bands(crop):
    """Return vertical ink bands [y0, y1, x0, x1] separated by empty rows."""
    mask = crop > 0
    row_has = mask.any(axis=1)
    bands = []
    start = None
    for y, has in enumerate(row_has):
        if has and start is None:
            start = y
        elif not has and start is not None:
            cols = np.where(mask[start:y, :].any(axis=0))[0]
            bands.append([start, y - 1, int(cols[0]), int(cols[-1])])
            start = None
    if start is not None:
        cols = np.where(mask[start:, :].any(axis=0))[0]
        bands.append([start, len(row_has) - 1, int(cols[0]), int(cols[-1])])
    return bands


def _line_metrics(boxes):
    heights = [y1 - y0 + 1 for (_, y0, _, y1) in boxes]
    hmax = max(heights)
    tall = [h for h in heights if h >= 0.80 * hmax]
    H = float(np.median(tall)) if tall else float(hmax)
    base_boxes = [b for b, h in zip(boxes, heights) if h >= 0.45 * hmax]
    if not base_boxes:
        base_boxes = boxes
    H = max(H, 1.0)
    bottoms = [float(b[3]) for b in base_boxes]
    min_bottom = min(bottoms)
    near = [v for v in bottoms if v <= min_bottom + 0.12 * H]
    baseline = float(np.median(near)) if near else min_bottom
    return H, baseline


def _punctuation_char(crop, box, H, baseline):
    """Geometry-based punctuation detection. Returns a character or None."""
    x0, y0, x1, y1 = box
    w = x1 - x0 + 1
    h = y1 - y0 + 1
    cy = (y0 + y1) / 2.0

    if h < 0.42 * H:
        aspect = w / max(h, 1)
        if aspect >= 2.0:
            return '_' if y1 > baseline - 0.15 * H else '-'
        if cy < baseline - 0.55 * H:
            return '"' if aspect > 0.75 else "'"
        if y1 > baseline + 0.05 * H or (h > 1.35 * w and y1 > baseline - 0.05 * H):
            return ','
        return '.'

    bands = _row_bands(crop)
    if len(bands) >= 2:
        top = bands[0]
        bottom = bands[-1]
        top_h = top[1] - top[0] + 1
        bot_h = bottom[1] - bottom[0] + 1
        top_w = top[3] - top[2] + 1

        if bot_h < 0.36 * H and top_h >= 0.45 * H:
            return '!' if top_w / max(top_h, 1) < 0.45 else '?'

        if all((b[1] - b[0] + 1) < 0.34 * H for b in bands):
            if len(bands) == 2:
                ratios = [(b[3] - b[2] + 1) / max(b[1] - b[0] + 1, 1) for b in bands]
                if ratios[0] > 2.0 and ratios[1] > 2.0:
                    return '='
            if bottom[1] > baseline + 0.08 * H or bot_h > 1.5 * top_h:
                return ';'
            return ':'
    return None


def _merge_punct_pairs(boxes, H, baseline):
    """Merge vertically stacked tiny glyphs into colon/semicolon entries."""
    entries = []
    i = 0
    while i < len(boxes):
        box = boxes[i]
        x0, y0, x1, y1 = box
        w = x1 - x0 + 1
        h = y1 - y0 + 1
        if h < 0.34 * H and i + 1 < len(boxes):
            nbox = boxes[i + 1]
            nx0, ny0, nx1, ny1 = nbox
            nw = nx1 - nx0 + 1
            nh = ny1 - ny0 + 1
            overlap = min(x1, nx1) - max(x0, nx0) + 1
            if nh < 0.34 * H and overlap >= 0.5 * min(w, nw):
                upper, lower = (box, nbox) if y0 <= ny0 else (nbox, box)
                vgap = lower[1] - upper[3] - 1
                if -4 <= vgap <= 0.45 * H:
                    lower_bottom = max(lower[3], upper[3])
                    uh = upper[3] - upper[1] + 1
                    uw = upper[2] - upper[0] + 1
                    lh = lower[3] - lower[1] + 1
                    lw = lower[2] - lower[0] + 1
                    if uw / max(uh, 1) >= 2.0 and lw / max(lh, 1) >= 2.0:
                        forced = '='
                    elif lower_bottom > baseline + 0.08 * H:
                        forced = ';'
                    else:
                        forced = ':'
                    entries.append({
                        'bbox': (min(x0, nx0), min(y0, ny0), max(x1, nx1), max(y1, ny1)),
                        'forced': forced,
                    })
                    i += 2
                    continue
        entries.append({'bbox': box, 'forced': None})
        i += 1
    return entries


X_HEIGHT_LOWER = set('acemnorsuvwxz')
DESCENDER_LOWER = set('gjpqy')


def _adjust_case(ch, box, H, baseline, mixed, crop=None, standalone=False):
    if not ch.isalpha():
        return ch
    x0, y0, x1, y1 = box
    low = ch.lower()
    h = y1 - y0 + 1
    if low == 'i':
        if crop is not None and len(_row_bands(crop)) >= 2:
            return 'i'
        if h >= 0.86 * H:
            return 'I' if standalone else 'l'
        return ch
    if not mixed:
        return ch
    if low in DESCENDER_LOWER:
        return low if y1 > baseline + 0.14 * H else low.upper()
    if low in X_HEIGHT_LOWER:
        return low if h < 0.86 * H else low.upper()
    return ch


def _group_lines(boxes):
    """Group character boxes into text lines ordered top-to-bottom."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: (b[1] + b[3]) / 2.0)
    lines = []
    for b in ordered:
        x0, y0, x1, y1 = b
        h = y1 - y0 + 1
        placed = False
        for line in lines:
            ly0, ly1 = line['y0'], line['y1']
            lh = ly1 - ly0 + 1
            overlap = min(y1, ly1) - max(y0, ly0) + 1
            if overlap >= 0.45 * min(h, lh):
                line['boxes'].append(b)
                line['y0'] = min(ly0, y0)
                line['y1'] = max(ly1, y1)
                placed = True
                break
        if not placed:
            lines.append({'y0': y0, 'y1': y1, 'boxes': [b]})
    lines.sort(key=lambda l: l['y0'])
    return [sorted(l['boxes'], key=lambda b: (b[0], b[1])) for l in lines]


def _recognize_text(binary, boxes, model, labels, transpose_input=False):
    """Recognize a sequence of characters including spaces and punctuation."""
    H, baseline = _line_metrics(boxes)
    entries = _merge_punct_pairs(boxes, H, baseline)

    glyph_heights = [
        e['bbox'][3] - e['bbox'][1] + 1
        for e in entries
        if e['forced'] is None and (e['bbox'][3] - e['bbox'][1] + 1) >= 0.45 * H
    ]
    space_ref = float(np.median(glyph_heights)) if glyph_heights else H
    space_threshold = 0.33 * space_ref
    mixed = (
        len(glyph_heights) >= 2
        and any(h < 0.86 * H for h in glyph_heights)
        and any(h >= 0.86 * H for h in glyph_heights)
    )

    characters = []
    for idx, entry in enumerate(entries):
        x0, y0, x1, y1 = entry['bbox']
        gap_before = x0 - entries[idx - 1]['bbox'][2] - 1 if idx > 0 else 10 ** 9
        gap_after = entries[idx + 1]['bbox'][0] - x1 - 1 if idx + 1 < len(entries) else 10 ** 9
        standalone = gap_before > space_threshold and gap_after > space_threshold
        if idx > 0:
            prev_x1 = entries[idx - 1]['bbox'][2]
            gap = x0 - prev_x1 - 1
            if gap > space_threshold:
                characters.append({
                    'char': ' ',
                    'confidence': 100.0,
                    'probabilities': [],
                    'bbox': [int(prev_x1 + 1), int(y0), int(x0 - 1), int(y1)],
                })

        if entry['forced'] is not None:
            characters.append({
                'char': entry['forced'],
                'confidence': 95.0,
                'probabilities': [],
                'bbox': [int(x0), int(y0), int(x1), int(y1)],
            })
            continue

        crop = binary[y0:y1 + 1, x0:x1 + 1]
        punct = _punctuation_char(crop, (x0, y0, x1, y1), H, baseline)
        if punct is not None:
            characters.append({
                'char': punct,
                'confidence': 92.0,
                'probabilities': [],
                'bbox': [int(x0), int(y0), int(x1), int(y1)],
            })
            continue

        normalized = _normalize_char(crop)
        if normalized is None:
            continue
        char_img = normalized.reshape(1, 28, 28, 1).astype('float32') / 255.0
        if transpose_input:
            char_img = char_img.transpose(0, 2, 1, 3)
        predicted, confidence, probabilities = _predict_with_model(model, char_img, labels)
        predicted = _adjust_case(predicted, (x0, y0, x1, y1), H, baseline, mixed, crop, standalone)
        while len(probabilities) < 5:
            probabilities.append({'label': '?', 'probability': 0.0})
        characters.append({
            'char': predicted,
            'confidence': confidence,
            'probabilities': probabilities,
            'bbox': [int(x0), int(y0), int(x1), int(y1)],
        })

    merged = []
    i = 0
    while i < len(characters):
        cur = characters[i]
        if cur['char'] == "'" and i + 1 < len(characters):
            nxt = characters[i + 1]
            if nxt['char'] == "'":
                ax0, ay0, ax1, ay1 = cur['bbox']
                bx0, by0, bx1, by1 = nxt['bbox']
                gap = bx0 - ax1 - 1
                overlap = min(ay1, by1) - max(ay0, by0) + 1
                if gap <= 0.35 * H and overlap >= 0.5 * min(ay1 - ay0 + 1, by1 - by0 + 1):
                    merged.append({
                        'char': '"',
                        'confidence': 94.0,
                        'probabilities': [],
                        'bbox': [int(ax0), int(min(ay0, by0)), int(bx1), int(max(ay1, by1))],
                    })
                    i += 2
                    continue
        merged.append(cur)
        i += 1
    return merged


@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json(silent=True) or {}
    if 'image' not in payload:
        return jsonify({'error': 'No image provided'}), 400

    data = payload['image']
    try:
        data = base64.b64decode(data.split(',', 1)[1])
    except Exception:
        return jsonify({'error': 'Invalid image encoding'}), 400

    nparr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return jsonify({'error': 'Could not decode image'}), 400

    # Invert colors: canvas is white background with black drawing,
    # models expect black background with white figures
    img = cv2.bitwise_not(img)
    _, binary = cv2.threshold(img, 20, 255, cv2.THRESH_BINARY)

    mode = payload.get('mode', 'digit')  # 'digit' or 'letter'
    use_text_mode = mode == 'letter' and (
        (text_trained and text_model is not None)
        or (letter_trained and letter_model is not None)
    )
    if mode == 'letter' and not use_text_mode:
        mode = 'digit'

    boxes = _segment_characters(binary, max_aspect=1.45 if use_text_mode else 1.2)
    if not boxes:
        return jsonify({'error': 'No drawing detected'}), 400
    boxes = boxes[:40]

    try:
        if use_text_mode:
            if text_trained and text_model is not None:
                model = text_model
                labels = text_labels
                transpose_input = False
            else:
                # Legacy uppercase-only EMNIST model expects transposed input.
                model = letter_model
                labels = letter_labels
                transpose_input = True
            characters = []
            for line_index, line_boxes in enumerate(_group_lines(boxes)):
                if not line_boxes:
                    continue
                if characters:
                    lx0 = min(b[0] for b in line_boxes)
                    ly0 = min(b[1] for b in line_boxes)
                    lx1 = max(b[2] for b in line_boxes)
                    ly1 = max(b[3] for b in line_boxes)
                    characters.append({
                        'char': '\n',
                        'confidence': 100.0,
                        'probabilities': [],
                        'bbox': [int(lx0), int(ly0), int(lx1), int(ly1)],
                    })
                characters.extend(
                    _recognize_text(binary, line_boxes, model, labels, transpose_input)
                )
            char_type = 'letter'
        else:
            characters = []
            for x0, y0, x1, y1 in boxes:
                crop = binary[y0:y1 + 1, x0:x1 + 1]
                normalized = _normalize_char(crop)
                if normalized is None:
                    continue
                char_img = normalized.reshape(1, 28, 28, 1).astype('float32') / 255.0
                predicted, confidence, probabilities = _predict_with_model(
                    digit_model, char_img, digit_labels)
                while len(probabilities) < 5:
                    probabilities.append({'label': '?', 'probability': 0.0})
                characters.append({
                    'char': predicted,
                    'confidence': confidence,
                    'probabilities': probabilities,
                    'bbox': [int(x0), int(y0), int(x1), int(y1)]
                })
            char_type = 'digit'
    except Exception as e:
        return jsonify({'error': f'Prediction error: {e}'}), 500

    if not characters:
        return jsonify({'error': 'No drawing detected'}), 400

    predicted = ''.join(c['char'] for c in characters)
    confidence = sum(c['confidence'] for c in characters) / len(characters)
    # Top-5 chart shows the least confident character (the weakest link)
    weakest = min(characters, key=lambda c: c['confidence'])
    probabilities = weakest['probabilities']
    while len(probabilities) < 5:
        probabilities.append({'label': '?', 'probability': 0.0})

    return jsonify({
        'predicted': predicted,
        'confidence': confidence,
        'probabilities': probabilities,
        'characters': characters,
        'char_type': char_type,
        'mode': mode
    })


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, use_reloader=False, host='0.0.0.0', port=port)