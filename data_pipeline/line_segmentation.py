#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
Line Segmentation Pipeline via DBNet (Hedrax/AHDoc)
================================================================================
Uses the DBNet-based line segmentation model (Hedrax/AHDoc) for line-level
document segmentation on Ottoman Turkish manuscripts and historical printed pages.
The model outputs a probability map and a binary thresholded bitmap, from which
unclipped bounding polygons are extracted via pyclipper.
Note: the crops of the original bootstrapping run were produced with the AHDoc repository's own
batch-cropping script; this module re-implements the same post-processing (DBNet probability map,
contour polygons, unclipping, top-to-bottom ordering) as a runnable command-line tool.
================================================================================
"""

import os
import cv2
import numpy as np
import onnxruntime as ort
from shapely.geometry import Polygon
import pyclipper
from tqdm import tqdm

def resize_image(image, max_side_len=960):
    h, w = image.shape[:2]
    ratio = max_side_len / max(h, w)
    if ratio < 1.0:
        resize_h = int(round(h * ratio / 32) * 32)
        resize_w = int(round(w * ratio / 32) * 32)
    else:
        resize_h = int(round(h / 32) * 32)
        resize_w = int(round(w / 32) * 32)
    return cv2.resize(image, (resize_w, resize_h)), resize_h / h, resize_w / w

def box_score_fast(bitmap, _box):
    h, w = bitmap.shape[:2]
    box = _box.copy()
    xmin = np.clip(np.floor(box[:, 0].min()).astype(int), 0, w - 1)
    xmax = np.clip(np.ceil(box[:, 0].max()).astype(int), 0, w - 1)
    ymin = np.clip(np.floor(box[:, 1].min()).astype(int), 0, h - 1)
    ymax = np.clip(np.ceil(box[:, 1].max()).astype(int), 0, h - 1)

    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    box[:, 0] = box[:, 0] - xmin
    box[:, 1] = box[:, 1] - ymin
    cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
    return cv2.mean(bitmap[ymin:ymax + 1, xmin:xmax + 1], mask)[0]

def unclip(box, unclip_ratio=3.0):
    poly = Polygon(box)
    distance = poly.area * unclip_ratio / poly.length
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = np.array(offset.Execute(distance))
    return expanded

def custom_polygons_from_bitmap(pred, bitmap, dest_width, dest_height, unclip_ratio=3.0, box_thresh=0.3):
    pred = pred[..., 0]
    bitmap = bitmap[..., 0]
    boxes = []

    contours, _ = cv2.findContours(bitmap.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        epsilon = 0.002 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        points = approx.reshape((-1, 2))

        score = box_score_fast(pred, points)
        if score < box_thresh:
            continue

        if points.shape[0] > 2:
            box = unclip(points, unclip_ratio=unclip_ratio)
            if box.size == 0:
                continue
            boxes.append(box)
    return boxes

def segment_page(session, image_path, out_dir, bin_thresh=0.3, box_thresh=0.3, unclip_ratio=3.0, max_side=960):
    """Run the AHDoc DBNet ONNX model on one page and write line crops sorted top-to-bottom by centroid."""
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    resized, ry, rx = resize_image(img, max_side)
    x = resized.astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = x.transpose(2, 0, 1)[None]
    pred = session.run(None, {session.get_inputs()[0].name: x})[0][0].transpose(1, 2, 0)
    bitmap = (pred > bin_thresh).astype(np.uint8)
    polys = custom_polygons_from_bitmap(pred, bitmap, w, h, unclip_ratio=unclip_ratio, box_thresh=box_thresh)
    boxes = []
    for poly in polys:
        pts = poly.reshape(-1, 2).astype(np.float32)
        pts[:, 0] /= rx
        pts[:, 1] /= ry
        x0, y0, bw, bh = cv2.boundingRect(pts.astype(np.int32))
        x0, y0 = max(0, x0), max(0, y0)
        boxes.append((y0 + bh / 2.0, x0, y0, min(w, x0 + bw), min(h, y0 + bh)))
    boxes.sort()
    stem = os.path.splitext(os.path.basename(image_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for k, (_, x0, y0, x1, y1) in enumerate(boxes, 1):
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        fn = f"{stem}_{k}.png"
        cv2.imwrite(os.path.join(out_dir, fn), img[y0:y1, x0:x1])
        out.append({"crop": fn, "box": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]})
    return out


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser(description="AHDoc (DBNet) line segmentation; writes crops sorted top-to-bottom")
    ap.add_argument("--model", required=True, help="AHDoc text_detection_model.onnx")
    ap.add_argument("--images", required=True, help="directory of page images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin-thresh", type=float, default=0.3)
    ap.add_argument("--box-thresh", type=float, default=0.3)
    ap.add_argument("--unclip", type=float, default=3.0)
    a = ap.parse_args()
    sess = ort.InferenceSession(a.model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    index = {}
    for fn in tqdm(sorted(os.listdir(a.images))):
        if fn.lower().endswith((".png", ".jpg", ".jpeg", ".tif")):
            index[fn] = segment_page(sess, os.path.join(a.images, fn), a.out, a.bin_thresh, a.box_thresh, a.unclip)
    json.dump(index, open(os.path.join(a.out, "boxes.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
