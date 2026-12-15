
from collections import Counter
from contextlib import redirect_stdout
import importlib
import importlib.metadata
import io
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pandas as pd

from .common import (CONFIG, DATASETS, METHODS, RESULT, ROOT, digest, image, method_path,
                     read_json, sha_file, stamp, write_json)


OUTPUT = RESULT / "Object_Detection"
CLASS_MAP = {"D1": {"person": 0}, "D4": {"People": 0, "Car": 2, "Bus": 5}}
CLASS_NAMES = {0: "person", 2: "car", 5: "bus"}
SUPPORT = {"D1": {0: 145}, "D4": {0: 101, 2: 240, 5: 4}}
THRESHOLDS = np.linspace(0.50, 0.95, 10)


def import_coco():
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    return COCO, COCOeval

def ground_truth(dataset, pairs):
    classes = CLASS_MAP[dataset]
    counts = Counter()
    records = []
    mismatches = 0
    for pair in pairs:
        node = ET.parse(ROOT / pair["annotation"]).getroot()
        w, h = pair["width"], pair["height"]
        assert (int(node.findtext("size/width")), int(node.findtext("size/height"))) == (w, h)
        if node.findtext("filename", "").rsplit(".", 1)[0] != pair["id"]:
            mismatches += 1
        objects = []
        for obj in node.findall("object"):
            name = obj.findtext("name")
            if name not in classes:
                raise ValueError(f"Unexpected annotation class {name!r} in {pair['annotation']}")
            a, b, c, d = [int(obj.findtext("bndbox/" + tag)) for tag in ("xmin", "ymin", "xmax", "ymax")]
            if not (0 <= a < c <= w and 0 <= b < d <= h):
                raise ValueError(f"Invalid box in {pair['annotation']}: {(a,b,c,d)}")
            label = classes[name]
            counts[label] += 1
            objects.append({"class_id": label, "xyxy": [a,b,c,d]})
        records.append({"image_id": pair["id"], "width": w, "height": h,
                        "annotation": pair["annotation"], "objects": objects})
    if counts != SUPPORT[dataset]:
        raise ValueError(f"{dataset}: unexpected class counts {counts}")
    data = {"class_names": {k: CLASS_NAMES[k] for k in classes.values()},
            "embedded_filename_mismatches": mismatches, "images": records}
    write_json(OUTPUT / DATASETS[dataset][0] / "ground_truth.json", data)
    return records

def overlap(reference, prediction):
    a, b, c, d = reference
    x, y, z, t = prediction
    intersection = max(0, min(c,z) - max(a,x)) * max(0, min(d,t) - max(b,y))
    union = (c-a)*(d-b) + (z-x)*(t-y) - intersection
    return intersection / union if union > 0 else 0.0

def match(objects, predictions, allowed, confidence=None, iou=None):
    confidence = CONFIG["operating_conf"] if confidence is None else confidence
    iou = CONFIG["matching_iou"] if iou is None else iou
    gt = [o for o in objects if o["class_id"] in allowed]
    preds = sorted((p for p in predictions if p["class_id"] in allowed and p["confidence"] >= confidence),
                   key=lambda o: -o["confidence"])
    remaining = set(range(len(gt)))
    matched, false_positives = [], []
    for p in preds:
        best, best_overlap = None, iou
        for index in sorted(remaining):
            target = gt[index]
            if target["class_id"] != p["class_id"]:
                continue
            score = overlap(target["xyxy"], p["xyxy"])
            if score >= iou and (best is None or score > best_overlap):
                best, best_overlap = index, score
        if best is None:
            false_positives.append(p)
        else:
            remaining.remove(best)
            matched.append((p, gt[best], best_overlap))
    return matched, false_positives, [gt[i] for i in sorted(remaining)]

def counts_row(tp, fp, fn, sum_iou):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall,
            "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "mean_matched_IoU": sum_iou / tp if tp else None,
            "ground_truth_count": tp + fn, "operating_prediction_count": tp + fp}

def coco_boxes(records, predictions, class_ids):
    COCO, COCOeval = import_coco()
    images, annotations, detections = [], [], []
    for num, record in enumerate(records, 1):
        images.append({"id": num, "width": record["width"], "height": record["height"]})
        for box in record["objects"]:
            if box["class_id"] not in class_ids:
                continue
            x,y,x2,y2 = box["xyxy"]
            annotations.append({"id": len(annotations)+1, "image_id": num, "category_id": box["class_id"],
                                "bbox": [x,y,x2-x,y2-y], "area": (x2-x)*(y2-y), "iscrowd": 0})
        for box in predictions[record["image_id"]]:
            if box["class_id"] not in class_ids:
                continue
            x,y,x2,y2 = box["xyxy"]
            detections.append({"image_id": num, "category_id": box["class_id"],
                               "bbox": [x,y,x2-x,y2-y], "score": box["confidence"]})
    if not detections:
        return {k: {"AP50": 0.0, "AP50_95": 0.0, "curve": [0.0]*101} for k in class_ids}
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"info": {}, "images": images, "annotations": annotations,
                      "categories": [{"id": k, "name": CLASS_NAMES[k]} for k in class_ids]}
        gt.createIndex()
        evaluator = COCOeval(gt, gt.loadRes(detections), "bbox")
        evaluator.params.catIds = sorted(class_ids)
        evaluator.params.imgIds = [p["id"] for p in images]
        evaluator.params.iouThrs = THRESHOLDS
        evaluator.params.maxDets = [1, 10, CONFIG["max_det"]]
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    values = {}
    for index, key in enumerate(sorted(class_ids)):
        scores = precision[:, :, index]
        defined = scores >= 0
        values[key] = {
            "AP50": float(scores[0, defined[0]].mean()) if defined[0].any() else None,
            "AP50_95": float(scores[defined].mean()) if defined.any() else None,
            "curve": np.maximum(scores[0], 0).tolist(),
        }
    return values

def validate():
    target = {"class_id": 0, "xyxy": [1,1,11,11]}
    perfect = {**target, "confidence": 0.9}
    duplicate = {**target, "confidence": 0.8}
    wrong_class = {**perfect, "class_id": 2}
    missed = {**target, "xyxy": [30,30,40,40]}
    tp, fp, fn = match([target, missed], [perfect, duplicate, wrong_class], {0})
    assert (len(tp), len(fp), len(fn), tp[0][2]) == (1,1,1,1.0)
    result = counts_row(1,1,1,1.0)
    assert result["precision"] == result["recall"] == result["F1"] == 0.5
    gt = [{"image_id": "a", "width": 60, "height": 60, "objects": [target]}]
    assert np.isclose(coco_boxes(gt, {"a": [perfect, wrong_class]}, [0])[0]["AP50_95"], 1)
    wrong_location = {**perfect, "xyxy": missed["xyxy"], "confidence": 0.95}
    assert np.isclose(coco_boxes(gt, {"a": [wrong_location, perfect]}, [0])[0]["AP50"], 0.5)
    assert coco_boxes(gt, {"a": [wrong_class]}, [0])[0]["AP50"] == 0

def score_method(records, predictions, class_ids, ap, scope):
    per_image = []
    sum_iou = 0.0
    for record in records:
        model_results = predictions[record["image_id"]]
        tp, fp, fn = match(record["objects"], model_results, class_ids)
        iou = sum(p[2] for p in tp)
        sum_iou += iou
        per_image.append({"image_id": record["image_id"], "scope": scope,
                          **counts_row(len(tp), len(fp), len(fn), iou),
                          "AP_prediction_count": sum(p["class_id"] in class_ids for p in model_results)})
    count = lambda key: sum(row[key] for row in per_image)
    summary = {"scope": scope, "images": len(records),
               **counts_row(count("TP"), count("FP"), count("FN"), sum_iou),
               "AP_prediction_count": count("AP_prediction_count")}
    for field in ("AP50", "AP50_95"):
        values = [ap[k][field] for k in class_ids if ap[k][field] is not None]
        summary[field] = float(np.mean(values)) if values else None
    return summary, per_image
