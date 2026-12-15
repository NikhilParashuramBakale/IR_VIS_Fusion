"""Score saved image-level detections against the frozen VOC benchmark."""
import argparse
from pathlib import Path

import pandas as pd
from .common import ROOT, METHODS, read_json
from .evaluate_fusion import save_frame
from . import detection_metrics as metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=tuple(metrics.CLASS_MAP))
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--method",action="append",choices=tuple(METHODS))
    a=p.parse_args()
    pairs=read_json(ROOT/"datasets/manifests/benchmark.json")[a.dataset]
    pairs=[{**x,"annotation":str((a.data_root/x["annotation"]).resolve())} for x in pairs]
    records=metrics.ground_truth(a.dataset,pairs)
    ids={x["id"] for x in pairs}
    classes=sorted(metrics.CLASS_MAP[a.dataset].values())
    rows=[]
    for method in a.method or METHODS:
        boxes=read_json(a.predictions/f"{method}.json")["images"]
        if boxes.keys()!=ids:
            p.error(f"{method} prediction IDs do not match the benchmark")
        row,_=metrics.score_method(records,boxes,classes,metrics.coco_boxes(records,boxes,classes),"primary")
        rows.append({"method":method,**row})
    save_frame(a.output,pd.DataFrame(rows))

if __name__=="__main__":
    main()
