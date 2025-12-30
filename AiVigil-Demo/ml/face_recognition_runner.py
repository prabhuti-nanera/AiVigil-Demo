import argparse
import os
import sys
import json
import shutil
import subprocess
import time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--ref_image", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--notebook", required=True)
    parser.add_argument("--config", help="Original config path, ignored as we generate new one")
    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Copy notebook to output directory
    dest_nb = os.path.join(args.output_dir, "run_face.ipynb")
    shutil.copy2(args.notebook, dest_nb)

    # 2. Locate yolov8n.pt
    # Try next to the notebook
    nb_dir = os.path.dirname(args.notebook)
    yolo_path = os.path.join(nb_dir, "yolov8n.pt")
    if not os.path.exists(yolo_path):
        # Try next to this script
        yolo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.pt")
    
    if not os.path.exists(yolo_path):
        # Fallback to string name, YOLO will try to download
        yolo_path = "yolov8n.pt"
    else:
        yolo_path = os.path.abspath(yolo_path)

    # 3. Create config.json in output directory
    config = {
        "video_path": os.path.abspath(args.video),
        "ref_img_path": os.path.abspath(args.ref_image),
        "all_frames_dir": "all_frames",
        "unique_frames_dir": "unique_frames",
        "matched_frames_dir": "matched_frames",
        "phash_threshold": 3,
        "yolo_model": yolo_path,
        "face_model": "buffalo_l",
        "cosine_threshold": 0.32,
        "max_threads": 4,
        "output_json": "person_events.json"
    }

    config_path = os.path.join(args.output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

    # 4. Run notebook
    print(f"Starting execution in {args.output_dir}")
    print(f"Video: {args.video}")
    print(f"Ref Image: {args.ref_image}")
    try:
        import numpy
        print(f"Python: {sys.executable}")
        print(f"Numpy version: {numpy.__version__}")
    except:
        print("Could not import numpy in runner")
    
    env = os.environ.copy()
    
    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook",
        "--execute",
        "--inplace",
        "run_face.ipynb"
    ]

    p = subprocess.Popen(
        cmd,
        cwd=args.output_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        bufsize=1,
        universal_newlines=True
    )

    # Monitor progress
    # We can watch the 'all_frames' directory count or read stdout
    
    # Simple stdout reading thread or loop
    import threading

    def read_stream(stream, is_stderr=False):
        for line in stream:
            line = line.strip()
            if line:
                if is_stderr:
                    print(f"STDERR: {line}", file=sys.stderr)
                else:
                    print(line)
                    sys.stdout.flush()
            
            # Simple progress estimation based on files
            try:
                all_frames = os.path.join(args.output_dir, "all_frames")
                if os.path.exists(all_frames):
                    count = len(os.listdir(all_frames))
                    # We don't know total frames easily without parsing video, 
                    # but we can emit progress to show activity
                    # Let's just emit "PROGRESS: <count>"
                    # But the app expects 0-100. 
                    # We can assume some max or just pulse.
                    pass
            except:
                pass

    t_out = threading.Thread(target=read_stream, args=(p.stdout, False))
    t_err = threading.Thread(target=read_stream, args=(p.stderr, True))
    
    t_out.start()
    t_err.start()

    # Progress monitor thread
    def monitor_progress():
        while p.poll() is None:
            try:
                all_frames = os.path.join(args.output_dir, "all_frames")
                if os.path.exists(all_frames):
                    count = len(os.listdir(all_frames))
                    # Just show activity
                    print(f"PROGRESS {min(count, 99)}")
                    sys.stdout.flush()
                else:
                    print("PROGRESS 1")
                    sys.stdout.flush()
            except:
                pass
            time.sleep(2)

    t_mon = threading.Thread(target=monitor_progress)
    t_mon.start()
    
    # Wait for process
    p.wait()
    t_out.join()
    t_err.join()
    t_mon.join()

    # Check if successful
    if p.returncode == 0:
        print("Execution completed successfully")
    else:
        print(f"Execution failed with code {p.returncode}", file=sys.stderr)
        sys.exit(p.returncode)

if __name__ == "__main__":
    main()
