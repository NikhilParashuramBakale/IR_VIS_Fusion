"""Render saved image-level detections for a single image."""
import argparse
from pathlib import Path

import cv2

from evaluation.common import image, read_json
from evaluation.detection_metrics import CLASS_NAMES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("predictions",type=Path)
    p.add_argument("image_id")
    p.add_argument("output",type=Path)
    p.add_argument("--confidence",type=float,default=.25)
    a=p.parse_args()
    frame=image(a.image.resolve(),cv2.IMREAD_COLOR)
    for box in read_json(a.predictions.resolve())["images"][a.image_id]:
        if box["confidence"]<a.confidence:
            continue
        x,y,r,b=map(round,box["xyxy"])
        color=(40,220,90)
        cv2.rectangle(frame,(x,y),(r,b),color,2)
        label=f"{CLASS_NAMES[box['class_id']]} {box['confidence']:.2f}"
        cv2.putText(frame,label,(x,max(15,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(a.output),frame):
        raise OSError(a.output)

if __name__=="__main__":
    main()
