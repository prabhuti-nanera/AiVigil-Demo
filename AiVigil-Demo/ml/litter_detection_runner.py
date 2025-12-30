import argparse
import os
import sys
import cv2
import numpy as np
import json
import time
from ultralytics import YOLO

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def frame_to_timestamp(frame_idx, fps):
    if fps <= 0: return "00:00:00"
    total_seconds = frame_idx / fps
    h = int(total_seconds // 3600)
    m = int((total_seconds % 3600) // 60)
    s = int(total_seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def load_config(path):
    # Default config based on config.json
    cfg = {
        "event_detection": {
            "five_digit_threshold": 10000,
            "max_gap_frames": 2,
            "min_event_length": 5,
            "max_event_length": 300,
            "min_component_area": 800
        },
        "mog2": {
            "history": 2,
            "var_threshold": 30,
            "event_history": 1,
            "event_var_threshold": 25
        }
    }
    if path and os.path.exists(path):
        try:
            with open(path, 'r') as f:
                loaded = json.load(f)
                if "event_detection" in loaded: cfg["event_detection"].update(loaded["event_detection"])
                if "mog2" in loaded: cfg["mog2"].update(loaded["mog2"])
        except Exception as e:
            print(f"Error loading config: {e}", file=sys.stderr)
    return cfg

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default="litter.pt")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    cfg = load_config(args.config)

    # Paths
    frames_folder = os.path.join(args.output_dir, "frames")
    ensure_dir(frames_folder)
    final_results_dir = os.path.join(args.output_dir, "final_results")
    ensure_dir(final_results_dir)

    # Load Model
    try:
        model = YOLO(args.model)
    except Exception as e:
        print(f"Error loading model {args.model}: {e}", file=sys.stderr)
        # Try finding model in script dir
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "litter.pt")
        if os.path.exists(model_path):
            model = YOLO(model_path)
        else:
            # Try finding model in parent dirs (desktop/Litter)
            model_path = os.path.join(script_dir, "..", "..", "..", "..", "litter.pt")
            if os.path.exists(model_path):
                model = YOLO(model_path)
            else:
                 # Last resort: try just filename
                 try:
                     model = YOLO("litter.pt")
                 except:
                     print("Could not find litter.pt", file=sys.stderr)
                     return

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("Error opening video", file=sys.stderr)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Event Detection Params
    FIVE_DIGIT_THRESHOLD = cfg["event_detection"]["five_digit_threshold"]
    MAX_GAP_FRAMES = cfg["event_detection"]["max_gap_frames"]
    MIN_EVENT_LENGTH = cfg["event_detection"]["min_event_length"]
    MAX_EVENT_LENGTH = cfg["event_detection"]["max_event_length"]
    MIN_COMPONENT_AREA = cfg["event_detection"]["min_component_area"]

    # MOG2 for initial detection
    mog2 = cv2.createBackgroundSubtractorMOG2(
        history=cfg["mog2"]["history"],
        varThreshold=cfg["mog2"]["var_threshold"],
        detectShadows=False
    )

    # Benchmark frame (first frame)
    ret, frame0 = cap.read()
    if not ret:
        print("Could not read first frame", file=sys.stderr)
        return
    
    # Save benchmark frame
    benchmark_path = os.path.join(frames_folder, "frame_00000.jpg")
    cv2.imwrite(benchmark_path, frame0)
    
    img_bg = frame0
    gray_bg = cv2.cvtColor(img_bg, cv2.COLOR_BGR2GRAY)
    mog2.apply(gray_bg, learningRate=1.0)

    current_event = [] # List of (frame_idx, frame_path, frame_img)
    gap_counter = 0
    detection_results = []
    
    frame_idx = 1 # We read frame 0 already
    
    last_pct = -1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Progress update
        if total_frames > 0:
            pct = int((frame_idx / total_frames) * 100)
            if pct != last_pct and pct % 5 == 0:
                print(f"PROGRESS {pct}", flush=True)
                last_pct = pct

        # Frame Processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg = mog2.apply(gray, learningRate=0.0)
        _, fg = cv2.threshold(fg, 127, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7,7),np.uint8))

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
        clean = np.zeros_like(fg)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= MIN_COMPONENT_AREA:
                clean[labels == i] = 255

        changed_pixels = np.count_nonzero(clean)
        
        frame_name = f"frame_{frame_idx:05d}.jpg"
        # We don't save every frame to disk to save space/time, unless it's part of an event
        # But the original logic saved ALL frames. 
        # To match "preview", we might need to save frames that are events.
        
        is_event_frame = False
        if changed_pixels >= FIVE_DIGIT_THRESHOLD:
            current_event.append({'idx': frame_idx, 'img': frame, 'name': frame_name})
            gap_counter = 0
            if len(current_event) >= MAX_EVENT_LENGTH:
                # Force process current event
                process_event(current_event, model, gray_bg, cfg, frames_folder, final_results_dir, fps, detection_results)
                current_event = []
        else:
            if current_event:
                gap_counter += 1
                if gap_counter > MAX_GAP_FRAMES:
                    if len(current_event) >= MIN_EVENT_LENGTH:
                        process_event(current_event, model, gray_bg, cfg, frames_folder, final_results_dir, fps, detection_results)
                    current_event = []
                    gap_counter = 0
        
        frame_idx += 1

    # Process any remaining event
    if len(current_event) >= MIN_EVENT_LENGTH:
        process_event(current_event, model, gray_bg, cfg, frames_folder, final_results_dir, fps, detection_results)

    # Save JSON
    json_path = os.path.join(final_results_dir, "result.json")
    with open(json_path, "w") as f:
        json.dump({"events": detection_results}, f, indent=4)
    
    print(f"PROGRESS 100", flush=True)

def process_event(event_frames, model, gray_bg, cfg, frames_folder, final_results_dir, fps, detection_results):
    # event_frames is list of dict {'idx', 'img', 'name'}
    
    # We only process if we haven't already? 
    # Actually the logic is to run YOLO on each frame of the event.
    
    # MOG2 for event
    mog2_event = cv2.createBackgroundSubtractorMOG2(
        history=cfg["mog2"]["event_history"],
        varThreshold=cfg["mog2"]["event_var_threshold"],
        detectShadows=False
    )
    mog2_event.apply(gray_bg, learningRate=1.0)
    
    MIN_COMPONENT_AREA = cfg["event_detection"]["min_component_area"]
    
    found_litter = False
    
    for item in event_frames:
        frame = item['img']
        frame_name = item['name']
        frame_idx = item['idx']
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg = mog2_event.apply(gray, learningRate=0.0)
        _, fg = cv2.threshold(fg, 127, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
        
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
        mask = np.zeros_like(fg)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= MIN_COMPONENT_AREA:
                mask[labels == i] = 255
                
        masked = cv2.bitwise_and(frame, frame, mask=mask)
        results = model(masked, verbose=False)
        
        if len(results[0].boxes) > 0:
            timestamp = frame_to_timestamp(frame_idx, fps)
            
            # Save frame to disk so UI can load it
            frame_path = os.path.join(frames_folder, frame_name)
            cv2.imwrite(frame_path, frame) # Save original frame with boxes? Or just original?
            # The original code saves 'final' image with boxes in final_results_dir
            
            # Draw boxes on frame
            annotated_frame = frame.copy()
            count = 0
            for box in results[0].boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = f"{model.names[cls]} {conf:.2f}"
                cv2.rectangle(annotated_frame,(x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(annotated_frame,label,(x1,max(y1-10,15)), cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
                count += 1
            
            final_path = os.path.join(final_results_dir, f"event_{frame_idx:05d}_final.jpg")
            cv2.imwrite(final_path, annotated_frame)
            
            detection_results.append({
                "timestamp": timestamp,
                "frame": final_path,
                "count": count
            })
            
            # Send event to UI
            # Format: EVENT frame_path|timestamp|count
            # The UI loads frame_path. If we want it to show the annotated image, pass final_path.
            print(f"EVENT {final_path}|{timestamp}|{count}", flush=True)
            found_litter = True
            
            # Original code broke after first detection in an event?
            # "break" in the loop:
            # if len(results[0].boxes) > 0: ... break
            # Yes, it stops processing this event after finding litter once.
            break

if __name__ == "__main__":
    main()
