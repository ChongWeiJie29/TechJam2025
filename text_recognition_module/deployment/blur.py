# blur.py
import cv2
from ultralytics import YOLO
from paddleocr import PaddleOCR
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch
import numpy as np
import tempfile

tokenizer = AutoTokenizer.from_pretrained("iiiorg/piiranha-v1-detect-personal-information")
pii_model = AutoModelForTokenClassification.from_pretrained("iiiorg/piiranha-v1-detect-personal-information")
ocr = PaddleOCR(
    text_detection_model_name="PP-OCRv5_mobile_det",
    text_recognition_model_name="PP-OCRv5_mobile_rec",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)
yolo = YOLO("models/yolo11n.pt")


def extract_pii_spans(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, return_offsets_mapping=True)
    offset_mapping = inputs.pop("offset_mapping")[0]
    with torch.no_grad():
        outputs = pii_model(**inputs)
    predicted_ids = torch.argmax(outputs.logits, dim=-1)[0]
    labels = [pii_model.config.id2label[id.item()] for id in predicted_ids]
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    spans = []
    current = None
    for token, label, (start, end) in zip(tokens, labels, offset_mapping.tolist()):
        if token in tokenizer.all_special_tokens:
            continue
        if label.startswith("I-"):
            if current and current[2] == label:
                current[1] = end
            else:
                if current:
                    spans.append(current)
                current = [start, end, label]
        else:
            if current:
                spans.append(current)
                current = None
    if current:
        spans.append(current)
    return spans


def blur_sensitive_regions_in_video(video_path, filter_list=None):
    filter_list_lower = set(t.lower() for t in (filter_list or []))
    cap = cv2.VideoCapture(video_path)
    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Object blur (YOLO)
        results = yolo.predict(frame, verbose=False)
        r = results[0]

        for box, cls_id in zip(r.boxes.xyxy, r.boxes.cls):
            label = r.names[int(cls_id)]  # Convert class ID to string name
            if label.lower() in filter_list_lower:
                continue
            x1, y1, x2, y2 = map(int, box)
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (35, 35), 30)

        # Text blur (OCR + PII)
        scale_factor = 0.5
        small = cv2.resize(frame, None, fx=scale_factor, fy=scale_factor)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        result = ocr.predict(rgb)[0]
        for bbox, text, prob in zip(result['rec_boxes'], result['rec_texts'], result['rec_scores']):
            if text is not None and text.lower() in filter_list_lower:
                continue
            if len(extract_pii_spans(text)) == 0:
                continue
            x_min, y_min, x_max, y_max = [int(v / scale_factor) for v in bbox]
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(w, x_max), min(h, y_max)
            roi = frame[y_min:y_max, x_min:x_max]
            if roi.size > 0:
                frame[y_min:y_max, x_min:x_max] = cv2.GaussianBlur(roi, (35, 35), 30)

        out.write(frame)

    cap.release()
    out.release()
    return out_path


def blur_sensitive_regions_in_image(image_path, filter_list=None):
    filter_list_lower = set(t.lower() for t in (filter_list or []))
    frame = cv2.imread(image_path)

    # Object blur
    results = yolo.predict(frame, verbose=False)
    r = results[0]

    for box, cls_id in zip(r.boxes.xyxy, r.boxes.cls):
        label = r.names[int(cls_id)]  # Convert class ID to string name
        if label.lower() in filter_list_lower:
            continue
        x1, y1, x2, y2 = map(int, box)
        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (35, 35), 30)

    # Text blur
    scale_factor = 0.5
    small = cv2.resize(frame, None, fx=scale_factor, fy=scale_factor)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    result = ocr.predict(rgb)[0]
    for bbox, text, prob in zip(result['rec_boxes'], result['rec_texts'], result['rec_scores']):
        if text is not None and text.lower() in filter_list_lower:
            continue
        if len(extract_pii_spans(text)) == 0:
            continue
        x_min, y_min, x_max, y_max = [int(v / scale_factor) for v in bbox]
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(frame.shape[1], x_max), min(frame.shape[0], y_max)
        roi = frame[y_min:y_max, x_min:x_max]
        if roi.size > 0:
            frame[y_min:y_max, x_min:x_max] = cv2.GaussianBlur(roi, (35, 35), 30)

    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".png").name
    cv2.imwrite(out_path, frame)
    return out_path
