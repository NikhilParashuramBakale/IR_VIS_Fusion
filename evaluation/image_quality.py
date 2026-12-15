"""Compute the paper's shared-protocol image-quality results."""
import argparse
from pathlib import Path

from .common import ROOT, read_json
from . import evaluate_fusion as scorer

FIELDS = ["SSIM_VIS","SSIM_IR","SSIM_AVG","MI_VIS","MI_IR","MI_TOTAL","SF","AG","HIST_INTERSECTION","BC","BD"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    manifest=read_json(ROOT/"datasets/manifests/benchmark.json")
    for group in manifest.values():
        for pair in group:
            pair["paths"]={k:str((a.data_root/v).resolve()) for k,v in pair["paths"].items()}
    frame=scorer.run(manifest)
    columns=["dataset","image_id","method","category",*FIELDS]
    frame=frame[columns]
    for name,group in [("dataset",["dataset","method","category"]),("pooled",["method","category"])]:
        means=frame.groupby(group,sort=False)[FIELDS].mean().reset_index()
        scorer.save_frame(a.output/f"{name}.csv",means)

if __name__=="__main__":
    main()
