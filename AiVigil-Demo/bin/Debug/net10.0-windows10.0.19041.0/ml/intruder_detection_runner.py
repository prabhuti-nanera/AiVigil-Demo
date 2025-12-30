import argparse
import os
import sys
import time
import json
import shutil
import subprocess

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def find_nb():
    candidates = [
        # Direct paths
        os.path.join(os.path.expanduser("~"), "Desktop", "Intruder", "Intruder_Detection_13_12_2025.ipynb"),
        os.path.join(os.path.expanduser("~"), "Desktop", "BoundExe", "Intruder_Detection_13_12_2025.ipynb"),
        os.path.join(os.path.expanduser("~"), "Desktop", "Litter", "Intruder", "BoundExe", "Intruder_Detection", "Intruder_Detection_13_12_2025.ipynb"),
        # Relative paths
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "Intruder_Detection_13_12_2025.ipynb"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "Intruder_Detection", "Intruder_Detection_13_12_2025.ipynb"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return os.path.abspath(p)
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--notebook", default=None)
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    out_recursive = os.path.join(args.output_dir, "recursive_output")
    out_person_frames = os.path.join(out_recursive, "person_frames")
    ensure_dir(out_person_frames)

    nb_path = args.notebook
    if not nb_path or not os.path.exists(nb_path):
        nb_path = find_nb()
    
    if not nb_path or not os.path.exists(nb_path):
        print("Notebook not found", file=sys.stderr)
        sys.exit(1)
    
    print(f"Using notebook: {nb_path}")
    nb_dir = os.path.dirname(nb_path)

    env = os.environ.copy()
    env["INTRUDER_VIDEO_PATH"] = args.video
    if args.config and os.path.exists(args.config):
        env["INTRUDER_CONFIG_PATH"] = os.path.abspath(args.config)
    
    # We must run in the notebook's directory so it finds config.json and writes outputs locally
    cwd = nb_dir

    try:
        p = subprocess.Popen(
            [sys.executable, "-m", "jupyter", "nbconvert",
             "--to", "notebook",
             "--execute",
             "--ExecutePreprocessor.timeout=-1",
             "--ExecutePreprocessor.kernel_name=python3",
             "--output", os.path.join(args.output_dir, "executed.ipynb"),
             nb_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=cwd  # Run in notebook dir
        )
    except Exception as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)

    last_pct = -1
    # Monitor notebook's output directory (recursive_output in nb_dir)
    nb_out_recursive = os.path.join(nb_dir, "recursive_output")
    nb_out_frames = os.path.join(nb_out_recursive, "person_frames")

    while True:
        ret = p.poll()
        try:
            count = 0
            if os.path.isdir(nb_out_frames):
                count = sum(1 for n in os.listdir(nb_out_frames) if n.lower().endswith(".jpg"))
            if count != last_pct:
                print(f"PROGRESS {min(99, count)}", flush=True)
                last_pct = count
        except Exception:
            pass
        if ret is not None:
            break
        time.sleep(0.5)

    stdout, stderr = p.communicate()
    
    # Debug logging
    with open(os.path.join(args.output_dir, "run.log"), "w", encoding="utf-8") as f:
        f.write(f"Notebook: {nb_path}\n")
        f.write(f"CWD: {cwd}\n")
        f.write(f"Exit Code: {p.returncode}\n")
        f.write("STDOUT:\n")
        f.write(stdout.decode("utf-8", errors="ignore"))
        f.write("\nSTDERR:\n")
        f.write(stderr.decode("utf-8", errors="ignore"))

    if p.returncode != 0:
        print(stderr.decode("utf-8", errors="ignore"), file=sys.stderr)
        sys.exit(1)

    # Copy results from notebook's output folder to args.output_dir/recursive_output
    if os.path.isdir(nb_out_recursive):
        # Copy person_frames
        if os.path.isdir(nb_out_frames):
            for file in os.listdir(nb_out_frames):
                if file.lower().endswith(".jpg"):
                    shutil.copy2(os.path.join(nb_out_frames, file), os.path.join(out_person_frames, file))
        
        # Copy person_events.json
        nb_events = os.path.join(nb_out_recursive, "person_events.json")
        if os.path.exists(nb_events):
            shutil.copy2(nb_events, os.path.join(out_recursive, "person_events.json"))

    print("PROGRESS 100", flush=True)
    sys.exit(0)

if __name__ == "__main__":
    main()
