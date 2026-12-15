
"""Representative provenance replays with the original workspace supplied read-only."""
import ast
import csv
import hashlib
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import cv2
import numpy as np
import pywt
import torch

from evaluation.common import ROOT, image, read_json, write_json
from scripts.fuse import PIXEL, fuse

FEATURE = {
    "edge": ("feature_level.edge_fusion", "EdgeFeatureFusion",
             "legacy.feature_level.edge_fusion_fast", "EdgeFeatureFusionFast"),
    "segment": ("feature_level.segment_fusion", "SegmentFeatureFusion",
                "legacy.feature_level.segment_fusion_fast", "SegmentFeatureFusionFast"),
    "sift": ("legacy.feature_level.sift_fusion", "SIFTFeatureFusion",
             "feature_level.sift_fusion_fast", "SIFTFeatureFusionFast"),
    "deep": ("legacy.feature_level.deep_feature_fusion", "DeepFeatureFusion",
             "feature_level.deep_feature_fusion_fast", "DeepFeatureFusionFast"),
}
from hybrid_fusion import atsm_gf
from pixel_level import _shared

SOURCE=Path(sys.argv[1]).resolve()
os.environ["YOLO_CONFIG_DIR"]=str(ROOT/"runs/ultralytics")
os.environ["YOLO_OFFLINE"]="true"
os.environ["TORCH_HOME"]=str(Path.home()/".cache/torch")
def no_download(*_,**__):
    raise RuntimeError("Model cache unavailable in read-only audit")
torch.hub.download_url_to_file=no_download
torch.set_num_threads(4)
cv2.setNumThreads(1)

def original(path, funcs, scope):
    tree=ast.parse((SOURCE/path).read_text(encoding="utf-8-sig"))
    tree.body=[n for n in tree.body if getattr(n,"name",None) in funcs]
    exec(compile(tree,path,"exec"),scope)
    return SimpleNamespace(**scope)

def compare(a,b):
    a,b=np.asarray(a),np.asarray(b)
    result=dict(first_shape=list(a.shape),second_shape=list(b.shape),first_dtype=str(a.dtype),second_dtype=str(b.dtype))
    if a.shape==b.shape:
        diff=np.abs(a.astype(float)-b.astype(float))
        count=int(np.count_nonzero(diff))
        result.update(exact=count==0 and a.dtype==b.dtype,mae=float(diff.mean()),max=float(diff.max()),different=count,
                      percent=100*count/diff.size)
    return result

def gray(a):
    return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) if a.ndim==3 else a

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,SOURCE/path)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    return m

def feature_pair(key,path,m,c,v,i,options):
    src=module(path,"audit_"+m)
    dst=importlib.import_module(m)
    a=getattr(src,c)(**options)
    b=getattr(dst,c)(**options)
    if c=="SimpleDeepFusion":
        args=(cv2.cvtColor(image(v,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB),image(i))
        return gray(a.fuse_images(*args)),gray(b.fuse_images(*args))
    if c=="SIFTFeatureFusionFast":
        paths=[ROOT/"runs"/f"sift_{side}.png" for side in ("original","repository")]
        for engine,out in zip((a,b),paths,strict=True):
            engine.process(v,i,out)
        return tuple(image(out) for out in paths)
    return gray(a.fuse_images(*a.load_image_pair(v,i))[0]),gray(b.fuse_images(*b.load_image_pair(v,i))[0])

def compare_all():
    manifest=read_json(ROOT/"datasets/manifests/benchmark.json")
    results=[]; diagnostic=[]
    def record(d,p,k,a,b,variant="primary"):
        c=image(SOURCE/p["paths"][k])
        results.append(dict(dataset=d,id=p["id"],method=k,variant=variant,
                             original_repository=compare(a,b),original_archive=compare(a,c),repository_archive=compare(b,c)))
    pixel_path="feature/Pixel_level/final_fusion.py"
    pixel=original(pixel_path,[*("fuse_"+k+"_improved" for k in PIXEL),"rgb_to_ycrcb","ycrcb_to_rgb",
                               "to_monochrome","unpad","pad_to_multiple"],dict(cv2=cv2,np=np,pywt=pywt))
    duplicate=module("feature/Pixel_level/pixel_fusion_methods.py","batch_pixel_original")
    from hybrid_fusion import segment_gff as seg
    edge_path="Edge_Gradient/edge_feature_fusion_gray_final.py"
    edge=original(edge_path,("normalize01","to_gray_u8","EdgeFeatureFusionGray"),
                  dict(cv2=cv2,np=np,Path=Path,Dict=Dict,Optional=Optional,Tuple=Tuple,cp=None))
    seg_path="Segment/yolo_clade.py"
    seg_funcs=("load_rgb","load_gray_f32","bgr_to_gray_f32","gray_to_bgr_u8","resize_to_match",
               "build_yolo_mask","refine_mask_guided_filter","region_adaptive_fuse","save_gray")
    original_seg=original(seg_path,seg_funcs,dict(cv2=cv2,np=np,torch=torch,YOLO=seg.YOLO,os=os))
    frozen=read_json(ROOT/"configs/atsm_gf_selected.json")["parameters"]
    ats=module("ATSM_GF/fusion.py","audit_atsm")
    weights=SOURCE.parent/"yolov8s-seg.pt"
    cfg=read_json(ROOT/"configs/segment_gff.json")
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==cfg["weights_sha256"]
    edge_cfg=read_json(ROOT/"configs/edge_laplacian.json")
    folders={"edge":"01_Edge","segment":"02_Segment","sift":"03_SIFT","deep":"04_Deep"}
    for d,group in manifest.items():
        p=group[0]; v,i=[SOURCE/p["paths"][k] for k in ("vis","ir")]
        bgr,ir=image(v,cv2.IMREAD_COLOR),image(i)
        for key in PIXEL:
            fn="fuse_"+key+"_improved"
            if key=="gff":
                ref=cv2.ximgproc
                del cv2.ximgproc
                try: a=pixel.to_monochrome(getattr(pixel,fn)(bgr,ir))
                finally: cv2.ximgproc=ref
            else:
                a=pixel.to_monochrome(getattr(pixel,fn)(bgr,ir))
            b=fuse(key,v,i)
            record(d,p,key,a,b)
            alternate=duplicate.to_mono_u8(getattr(duplicate,fn)(bgr,ir))
            diagnostic.append(dict(dataset=d,method=key,case="alternate pixel default versus archive",metrics=compare(alternate,image(SOURCE/p["paths"][key]))))
            if key=="gff":
                record(d,p,key,pixel.to_monochrome(getattr(pixel,fn)(bgr,ir)),fuse(key,v,i,gff_backend="auto"),"contrib guided")
        record(d,p,"atsm_gf",ats.fuse(image(v),ir,ats.Parameters(**frozen)),fuse("atsm_gf",v,i))
        selected=[p,group[len(group)//2],group[-1]]
        if d in ("D1","D2"):
            selected += [next(x for x in group if x["id"]==({"D1":"030003","D2":"002065"}[d]))]
        metadata={x["key"]:x for x in read_json(SOURCE/f"Edge_Gradient/Outputs_edge_{d.lower()}/fusion_metadata.json")}
        for q in selected:
            vv,ii=[SOURCE/q["paths"][k] for k in ("vis","ir")]
            settings=edge.EdgeFeatureFusionGray(edge_cfg.copy(),use_gpu=False)
            vg,ig=settings.load_pair(vv,ii)
            case=settings.adjust_for_mode(metadata[q["id"]]["mode"],vg)
            a=settings.fuse(vg,ig)[0]
            b=fuse("edge_lap",vv,ii)
            record(d,q,"edge_lap",a,b)
        def export(a):
            return np.clip(a*255,0,255).astype(np.uint8)
        def run_segment(m,ir_gray,visible=None):
            v0=m.load_rgb(str(v))
            vg=m.bgr_to_gray_f32(v0) if visible is None else visible
            ig=m.resize_to_match(vg,ir_gray)
            mv,mi=(m.build_yolo_mask(a,str(weights),.15,.45,True)
                   for a in (v0,m.gray_to_bgr_u8(ig)))
            soft=m.refine_mask_guided_filter(np.clip(mv+mi,0,1).astype(np.float32),ig,16,.01)
            return m.region_adaptive_fuse(vg,ig,soft,.6)
        a=run_segment(original_seg,original_seg.load_gray_f32(str(i)))
        b=fuse("segment_gff",v,i,weights=weights)
        record(d,p,"segment_gff",export(a),export(b))
        c=image(SOURCE/p["paths"]["segment_gff"])
        diagnostic.append(dict(dataset=d,method="segment_gff",case="round instead of original truncation",metrics=compare(np.rint(b*255).clip(0,255).astype(np.uint8),c)))
        j=ir.astype(np.float32)
        if j.max()>j.min():
            j=(j-j.min())/(j.max()-j.min())
        if not np.array_equal(j,original_seg.load_gray_f32(str(i))):
            q=run_segment(original_seg,j)
            diagnostic.append(dict(dataset=d,method="segment_gff",case="decoder grayscale IR",metrics=compare(export(q),c)))
        if d in ("D1","D4"):
            for key,(m,c,fast_m,fast_c) in FEATURE.items():
                folder=folders[key]+"_Feature_Fusion"
                name={"edge":"edge_feature_fusion","segment":"segment_feature_fusion",
                      "sift":"sift_feature_fusion","deep":"deep_feature_fusion"}[key]
                options={"use_gpu":False} if key in ("segment","deep") else {}
                a,b=feature_pair(key,f"feature/{folder}/{name}.py",m,c,v,i,options)
                record(d,p,key,a,b)
                source_fast=f"feature/{folder}/{name}_fast.py"
                a,b=feature_pair(key,source_fast,fast_m,fast_c,v,i,options)
                record(d,p,key,a,b,"fast")
                if key=="deep":
                    a,b=feature_pair(
                        key,
                        f"feature/{folder}/deep_feature_fusion_simple.py",
                        "legacy.feature_level.deep_feature_fusion_simple",
                        "SimpleDeepFusion",v,i,options)
                    record(d,p,key,a,b,"simple")
        write_json(ROOT/"runs/audit-output.json",dict(rows=results,diagnostics=diagnostic))
        print(d,"finished",flush=True)

if __name__=="__main__":
    compare_all()


