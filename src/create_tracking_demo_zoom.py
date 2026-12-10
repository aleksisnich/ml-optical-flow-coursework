"""Zoom-enhanced VisDrone optical-flow demo with benchmark-identical tracking.

Put this file NEXT TO create_tracking_demo.py and run from project root:
 python -u .\\src\\create_tracking_demo_zoom.py --sequence uav0000339_00001_v --target-id 19

The zoom follows the ground-truth box for DISPLAY ONLY. It does not initialize,
correct or influence the Tracker after the initial frame.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import create_tracking_demo as original

# Preserve the tested benchmark algorithm, rendering and IoU calculation.
_original_panel = original.render_panel

ZOOM_W = 270
ZOOM_H = 160
ZOOM_X = original.PANEL_W - ZOOM_W - 12
ZOOM_Y = 40 + original.IMAGE_H - ZOOM_H - 12


def render_panel_zoom(image, truth, tracker, method, frame):
    panel = _original_panel(image, truth, tracker, method, frame)
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in truth]
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    # 3x–8x illustrative enlargement, with a fixed minimum source crop.
    # The crop is only a visualization camera; its centre comes from GT.
    src_w = max(120.0, (x2-x1)*4.0, (y2-y1)*4.0 * ZOOM_W / ZOOM_H)
    src_h = src_w * ZOOM_H / ZOOM_W
    src_w = min(src_w, float(w))
    src_h = min(src_h, float(h))
    left = int(round(np.clip(cx - src_w / 2, 0, max(0, w-src_w))))
    top = int(round(np.clip(cy - src_h / 2, 0, max(0, h-src_h))))
    right = min(w, int(round(left + src_w)))
    bottom = min(h, int(round(top + src_h)))
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return panel

    zoom = cv2.resize(crop, (ZOOM_W, ZOOM_H), interpolation=cv2.INTER_LINEAR)
    sx = ZOOM_W / (right - left)
    sy = ZOOM_H / (bottom - top)

    def to_zoom(box):
        a, b, c, d = [float(v) for v in box]
        return (int(round((a-left)*sx)), int(round((b-top)*sy))), \
               (int(round((c-left)*sx)), int(round((d-top)*sy)))

    def dashed_box(box, color=(30, 200, 255), dash=9, gap=5):
        p1, p2 = to_zoom(box)
        xa, ya = p1
        xb, yb = p2
        for x0,y0,x1_,y1_ in ((xa,ya,xb,ya),(xa,yb,xb,yb),
                             (xa,ya,xa,yb),(xb,ya,xb,yb)):
            length = max(abs(x1_-x0), abs(y1_-y0))
            if not length:
                continue
            for offset in range(0, length, dash+gap):
                e = min(offset+dash, length)
                q0 = (round(x0+(x1_-x0)*offset/length), round(y0+(y1_-y0)*offset/length))
                q1 = (round(x0+(x1_-x0)*e/length), round(y0+(y1_-y0)*e/length))
                cv2.line(zoom, q0, q1, color, 2, cv2.LINE_AA)

    dashed_box(truth)
    if not tracker.lost:
        cv2.rectangle(zoom, *to_zoom(tracker.box), (70,235,90), 2, cv2.LINE_AA)

    # Dark title strip and bright boundary distinguish inset from the full frame.
    cv2.rectangle(zoom, (0,0), (ZOOM_W,25), (22,29,37), -1)
    cv2.putText(zoom, 'ZOOM x / GT-centered', (8,18),
                cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1, cv2.LINE_AA)
    panel[ZOOM_Y:ZOOM_Y+ZOOM_H, ZOOM_X:ZOOM_X+ZOOM_W] = zoom
    cv2.rectangle(panel, (ZOOM_X-2, ZOOM_Y-2),
                  (ZOOM_X+ZOOM_W+1, ZOOM_Y+ZOOM_H+1), (255,255,255), 2)
    return panel


# Run the original video writer, trackers, optical flow, and metric verification,
# changing only the view creation and the output MP4 filename.
original.render_panel = render_panel_zoom


def main():
    argv = sys.argv[1:]
    if '--output' not in argv:
        import argparse
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument('--sequence', default='uav0000339_00001_v')
        parser.add_argument('--target-id', type=int, default=19)
        parser.add_argument('--run-id', type=int)
        options, _ = parser.parse_known_args(argv)
        suffix = f'_run{options.run_id}' if options.run_id is not None else ''
        target = Path('results/tracking_demos') / (
            f'flow_4methods_ZOOM_{options.sequence}_ID{options.target_id}{suffix}.mp4'
        )
        sys.argv.extend(['--output', str(target)])
    original.main()


if __name__ == '__main__':
    main()
