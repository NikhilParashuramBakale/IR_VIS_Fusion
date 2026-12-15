
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "runs"
CONFIG = json.loads((ROOT / "configs/evaluation.json").read_text())
F = "Feature_and_Pixel_level_outputs"
DATASETS = {"D1": ("LLVIP", 50), "D2": ("SMOD", 100), "D3": ("MFAD", 48), "D4": ("M3FD", 51)}
METHODS = {
    "vis": ("VIS", "Source"), "ir": ("IR", "Source"),
    "laplacian": ("Laplacian Pyramid", "Pixel"), "dwt": ("DWT", "Pixel"),
    "dtcwt": ("DTCWT-style", "Pixel"), "gff": ("GFF", "Pixel"),
    "edge": ("Edge", "Feature"), "segment": ("Segment", "Feature"),
    "sift": ("SIFT", "Feature"), "deep": ("Deep", "Feature"),
    "edge_lap": ("Edge + Laplacian", "Hybrid"), "segment_gff": ("Segment + GFF", "Hybrid"),
    "atsm_gf": ("ATSM-GF", "Hybrid"),
}
FUSION = tuple(list(METHODS)[2:])
HYBRIDS = ("edge_lap", "segment_gff", "atsm_gf")
MANIFEST = ROOT / "datasets/manifests/benchmark.json"


def image(path, flag=cv2.IMREAD_GRAYSCALE):
    array = cv2.imread(str(ROOT / path), flag)
    if array is None or array.dtype != np.uint8:
        raise ValueError(f"Unreadable or unsupported image: {path}")
    return array


def stamp(path):
    data = (ROOT / path).stat()
    return [data.st_size, data.st_mtime_ns]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with (ROOT / path).open("rb") as source:
        for data in iter(lambda: source.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def write_text(path, text):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    temp.replace(path)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def out_path(dataset, key):
    return f"ATSM_GF/outputs/{dataset}/fused/{key}_atsm_gf_fused.png"


def method_path(pair, method):
    return pair["paths"][method]


def source_key(path, dataset):
    stem = path.stem
    if dataset == "D2":
        stem = stem.removesuffix("_rgb").removesuffix("_tir")
    return stem


def indexed(directory, dataset, suffix=""):
    result = {}
    for path in sorted((ROOT / directory).iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        if suffix and not path.stem.endswith(suffix):
            raise ValueError(f"Unexpected output name: {path}")
        key = source_key(path.with_name(path.stem.removesuffix(suffix) + path.suffix), dataset)
        if key in result:
            raise ValueError(f"Duplicate ID {key} in {directory}")
        result[key] = path.relative_to(ROOT).as_posix()
    return result


def build_manifest():
    import xml.etree.ElementTree as ET

    rows = {}
    for dataset, (name, expected) in DATASETS.items():
        source = f"To_eval/{dataset}"
        paths = {"vis": indexed(f"{source}/RGB", dataset), "ir": indexed(f"{source}/IR", dataset)}
        for method in FUSION[:4]:
            paths[method] = indexed(f"{F}/outputs_pixel/{dataset}/{method}/fused", dataset, f"_{method}_fused")
        for method in FUSION[4:8]:
            paths[method] = indexed(f"{F}/{dataset}/outputs/{method}/fused", dataset, f"_{method}_fused")
        paths["edge_lap"] = indexed(f"Edge_Gradient/Outputs_edge_{dataset.lower()}", dataset, "_fused_gray")
        paths["segment_gff"] = indexed(f"Segment/outputsyolo_{dataset.lower()}", dataset, "_fused")
        keys = set(paths["vis"])
        if len(keys) != expected or any(set(files) != keys for files in paths.values()):
            raise ValueError(f"{name}: source or archived method membership differs")
        group = []
        for key in sorted(keys):
            files = {method: entries[key] for method, entries in paths.items()}
            h, w = image(files["vis"]).shape
            if any(image(p).shape != (h, w) for method, p in files.items() if method != "vis"):
                raise ValueError(f"{name} {key}: mismatched image canvas")
            record = {"dataset": dataset, "id": key, "height": h, "width": w, "paths": files}
            annotation_dir = {"D1": "Annotations", "D4": "Annotation"}.get(dataset)
            if annotation_dir:
                annotation = f"{source}/{annotation_dir}/{key}.xml"
                root = ET.parse(ROOT / annotation).getroot()
                if (int(root.findtext("size/height")), int(root.findtext("size/width"))) != (h, w):
                    raise ValueError(f"{name} {key}: mismatched annotation canvas")
                record["annotation"] = annotation
            group.append(record)
        print(f"Manifest {name}: {len(group)}/{expected} pairs", flush=True)
        rows[dataset] = group
    write_json(MANIFEST, rows)
    return rows


def load_manifest():
    return read_json(MANIFEST)
