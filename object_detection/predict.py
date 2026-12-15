"""Run the manuscript's image-level detectors on a frozen benchmark subset."""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np

from evaluation.common import ROOT, image, read_json, sha_file, write_json
from evaluation.detection_metrics import CLASS_MAP, CLASS_NAMES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=("yolo11m","yolo26x"))
    p.add_argument("dataset",choices=tuple(CLASS_MAP))
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True,help="Directory for one JSON per input method")
    p.add_argument("--image-id", help="Optional single-pair inference smoke test")
    p.add_argument("--method",action="append",help="Repeat to select particular methods; default is all 13")
    a=p.parse_args()
    cfg=read_json(ROOT/"configs"/f"{a.model}.json")
    weights=a.weights.resolve(strict=True)
    if sha_file(weights)!=cfg.get("sha256",cfg.get("weights_sha256")):
        p.error("Checkpoint checksum differs from the manuscript configuration")
    os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/"runs"/"ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE","true")
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        p.error("The manuscript inference configuration requires CUDA and FP16")
    model=YOLO(str(weights),task="detect")
    if model.task!="detect" or any(model.names[k]!=v for k,v in CLASS_NAMES.items()):
        p.error("Unexpected detector task or COCO class mapping")
    pairs=read_json(ROOT/"datasets/manifests/benchmark.json")[a.dataset]
    if a.image_id:
        pairs=[x for x in pairs if x["id"]==a.image_id]
        if not pairs:
            p.error("ID not found in this benchmark subset")
    methods=a.method or list(pairs[0]["paths"])
    if not set(methods)<=pairs[0]["paths"].keys():
        p.error("Unknown input method")
    allowed=sorted(CLASS_MAP[a.dataset].values())
    cv2.setNumThreads(1)
    batch_size=cfg["batch"]
    for method in methods:
        predictions={}
        for offset in range(0,len(pairs),batch_size):
            batch=pairs[offset:offset+batch_size]
            images=[image((a.data_root/x["paths"][method]).resolve(),cv2.IMREAD_COLOR) for x in batch]
            options=dict(source=images,device=0,imgsz=640,rect=False,half=True,conf=.001,
                         max_det=300,classes=allowed,augment=False,verbose=False,save=False)
            if a.model=="yolo11m":
                options.update(iou=.45,agnostic_nms=False)
            else:
                options["end2end"]=True
            results=model.predict(**options)
            if a.model=="yolo26x" and not getattr(model.predictor.model,"end2end",False):
                raise RuntimeError("YOLO26x did not load its end-to-end head")
            for pair,result in zip(batch,results,strict=True):
                h,w=pair["height"],pair["width"]
                if tuple(result.orig_shape)!=(h,w):
                    raise ValueError(f"Unexpected image dimensions for {pair['id']}")
                boxes=[]
                for x,y,x2,y2,score,c in result.boxes.data.detach().cpu().numpy().tolist():
                    c=int(c)
                    if c not in allowed or not np.isfinite([x,y,x2,y2,score]).all():
                        raise ValueError(f"Invalid prediction for {pair['id']}")
                    if a.model=="yolo26x":
                        x,x2=max(0,min(w,x)),max(0,min(w,x2))
                        y,y2=max(0,min(h,y)),max(0,min(h,y2))
                    if x2>x and y2>y:
                        boxes.append({"class_id":c,"xyxy":[x,y,x2,y2],"confidence":score})
                predictions[pair["id"]]=boxes
        write_json(a.output/f"{method}.json",{"settings":cfg,"images":predictions})

if __name__=="__main__":
    main()
