#!/usr/bin/env python3
"""
face_recognition_module.py

Standalone enrollment + verification for Milestone 2.

Usage:
  # Enroll from webcam (interactive)
  python face_recognition_module.py --mode enroll --name Aman

  # Enroll from folder with images (images contain the person's face)
  python face_recognition_module.py --mode enroll --name Aman --images-dir ./images/Aman

  # Verify live from webcam (shows names on-screen)
  python face_recognition_module.py --mode verify

  # Verify a folder of test images (prints results)
  python face_recognition_module.py --mode verify --test-dir ./test_images

Main files produced:
  enrollments/people.json                - metadata for enrolled persons
  enrollments/<name>_emb.npy             - numpy array of embeddings (N x 128)
"""

import os
import argparse
import json
import time
from datetime import datetime
from typing import List, Dict, Optional

import numpy as np
import cv2

# Face recognition library (wrap import for friendly error message)
try:
    import face_recognition
except Exception as e:
    raise SystemExit(
        "face_recognition library is required. Install with:\n"
        "  pip install face_recognition\n\n"
        "If install fails on Windows, consider using conda or prebuilt wheels (Gohlke)."
    ) from e

ROOT = os.path.abspath(os.path.dirname(__file__))
ENROLL_DIR = os.path.join(ROOT, "enrollments")
METADATA_PATH = os.path.join(ENROLL_DIR, "people.json")
os.makedirs(ENROLL_DIR, exist_ok=True)


def _save_metadata(meta: Dict):
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _load_metadata() -> Dict:
    if not os.path.exists(METADATA_PATH):
        return {}
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class FaceRecognizer:
    def __init__(self, db_path: str = ENROLL_DIR, match_threshold: float = 0.45):
        """
        match_threshold: Euclidean distance threshold. Lower -> stricter.
        """
        self.db_path = db_path
        self.match_threshold = match_threshold
        self.metadata = _load_metadata()
        # mapping name -> (N x 128) embeddings numpy array
        self.embeddings = {}
        self._load_embeddings()

    def _emb_file(self, name: str) -> str:
        safe = name.replace(" ", "_")
        return os.path.join(self.db_path, f"{safe}_emb.npy")

    def _load_embeddings(self):
        self.embeddings = {}
        for name in list(self.metadata.keys()):
            path = self._emb_file(name)
            if os.path.exists(path):
                self.embeddings[name] = np.load(path)
            else:
                # metadata exists but array missing: drop metadata entry
                print(f"Warning: missing embeddings file for {name} -> removing metadata.")
                del self.metadata[name]
        # save metadata if changed
        _save_metadata(self.metadata)

    def _save_person_embeddings(self, name: str, embs: np.ndarray):
        path = self._emb_file(name)
        np.save(path, embs)
        self.metadata.setdefault(name, {})["created_at"] = datetime.utcnow().isoformat() + "Z"
        _save_metadata(self.metadata)
        self.embeddings[name] = embs

    def enroll_from_images(self, name: str, image_paths: List[str], require_faces: bool = True) -> Dict:
        """
        Enroll from a list of image paths. Detects faces and extracts encodings.
        Returns a dict with stats.
        """
        encs = []
        skipped = []
        for p in image_paths:
            img = face_recognition.load_image_file(p)
            boxes = face_recognition.face_locations(img, model="hog")
            if not boxes:
                skipped.append((p, "no_face"))
                continue
            # choose the largest face if multiple (heuristic)
            # face_encodings returns encodings in same order as boxes
            e = face_recognition.face_encodings(img, boxes)
            if not e:
                skipped.append((p, "no_encoding"))
                continue
            # pick first (or we could average multi-face)
            encs.append(e[0])

        if require_faces and not encs:
            raise RuntimeError("No face encodings found in provided images.")

        embs = np.vstack(encs).astype(np.float32) if encs else np.zeros((0, 128), dtype=np.float32)
        self._save_person_embeddings(name, embs)
        return {"name": name, "n_images": len(image_paths), "n_embeddings": len(encs), "skipped": skipped}

    def enroll_from_camera(self, name: str, n_images: int = 8, interval: float = 0.7, show: bool = True):
        """
        Capture frames from webcam until we have n_images with detectable faces.
        Saves embeddings stacked into numpy file.
        interval: seconds between accepted captures (helps get variety)
        """
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam for enrollment.")

        collected = []
        last_capture = 0.0
        print(f"[ENROLL] Press 'q' to quit early. Capturing until {n_images} good face images collected.")
        while len(collected) < n_images:
            ret, frame = cap.read()
            if not ret:
                print("No frame from camera; retrying...")
                time.sleep(0.2)
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb, model="hog")
            # draw boxes
            for (top, right, bottom, left) in boxes:
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            msg = f"Collected: {len(collected)}/{n_images}"
            cv2.putText(frame, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("Enroll - Press SPACE to capture or wait for auto-capture", frame)
            key = cv2.waitKey(1) & 0xFF
            # manual capture on space
            if key == ord(" "):
                now = time.time()
                if now - last_capture < interval and collected:
                    print("Too soon since last capture; wait a bit.")
                else:
                    if boxes:
                        encs = face_recognition.face_encodings(rgb, boxes)
                        if encs:
                            collected.append(encs[0])
                            last_capture = now
                            print(f"Captured image {len(collected)}/{n_images}")
                        else:
                            print("Face detected but encoding failed; try again.")
                    else:
                        print("No face detected in that frame; try again.")
            # auto-capture once per interval if face present
            elif time.time() - last_capture >= interval and boxes:
                encs = face_recognition.face_encodings(rgb, boxes)
                if encs:
                    collected.append(encs[0])
                    last_capture = time.time()
                    print(f"Auto-captured image {len(collected)}/{n_images}")
            elif key == ord("q"):
                print("Enrollment cancelled by user.")
                break

        cap.release()
        cv2.destroyAllWindows()

        if not collected:
            raise RuntimeError("No embeddings captured during enrollment.")

        embs = np.vstack(collected).astype(np.float32)
        self._save_person_embeddings(name, embs)
        return {"name": name, "n_embeddings": len(embs)}

    def list_enrolled(self) -> List[str]:
        return sorted(list(self.embeddings.keys()))

    def recognize_frame(self, frame_bgr, top_k: int = 1) -> List[Dict]:
        """
        Detect faces in BGR frame, compute encodings, and compare to enrolled embeddings.
        Returns list of detections:
         [{name, distance, bbox: (top,right,bottom,left)} ...]
        If multiple enrolled embeddings for a person, distance is min across them.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        encodings = face_recognition.face_encodings(rgb, boxes)
        results = []
        for bbox, enc in zip(boxes, encodings):
            best_name = "unknown"
            best_dist = float("inf")
            for name, embs in self.embeddings.items():
                if embs.size == 0:
                    continue
                # compute distances to each stored embedding
                dists = np.linalg.norm(embs - enc, axis=1)
                min_d = float(np.min(dists))
                if min_d < best_dist:
                    best_dist = min_d
                    best_name = name
            recognized = best_dist <= self.match_threshold
            results.append({
                "name": best_name if recognized else "unknown",
                "distance": best_dist,
                "bbox": bbox,
                "raw_name": best_name,
                "recognized": bool(recognized),
            })
        return results

    def verify_image(self, image_path: str) -> List[Dict]:
        img = face_recognition.load_image_file(image_path)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return self.recognize_frame(bgr)

    def verify_dir(self, dir_path: str):
        results = {}
        for fname in sorted(os.listdir(dir_path)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(dir_path, fname)
            res = self.verify_image(path)
            results[fname] = res
        return results


# ---------------- CLI / main -------------------------------------------------
def enroll_mode(args):
    fr = FaceRecognizer(match_threshold=args.threshold)
    name = args.name
    if not name:
        raise SystemExit("Enroll mode requires --name NAME")

    if args.images_dir:
        # collect images in folder
        imgs = []
        for fn in sorted(os.listdir(args.images_dir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                imgs.append(os.path.join(args.images_dir, fn))
        if not imgs:
            raise SystemExit("No images found in --images-dir")
        stats = fr.enroll_from_images(name, imgs)
        print("Enroll result:", stats)
    else:
        stats = fr.enroll_from_camera(name, n_images=args.n_images, interval=args.interval)
        print("Enroll result:", stats)
    print("Currently enrolled:", fr.list_enrolled())


def verify_mode(args):
    fr = FaceRecognizer(match_threshold=args.threshold)
    print("Enrolled persons:", fr.list_enrolled())
    if args.test_dir:
        results = fr.verify_dir(args.test_dir)
        for fname, dets in results.items():
            print(f"{fname}:")
            if not dets:
                print("  no faces detected")
            for d in dets:
                print(f"  name={d['name']}, dist={d['distance']:.3f}, bbox={d['bbox']}")
        return

    # live webcam verification with simple smoothing
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam for verify mode.")
    consecutive_needed = args.consecutive
    name_history = []  # last recognized per detection frame aggregated
    print("Verify: press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue
        detections = fr.recognize_frame(frame)
        # overlay
        for d in detections:
            (top, right, bottom, left) = d["bbox"]
            label = f"{d['name']} ({d['distance']:.2f})"
            color = (0, 255, 0) if d["recognized"] else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imshow("Verify (q to quit)", frame)

        # smoothing logic: if at least one detection and same name seen for consecutive_needed frames, print welcome
        if detections:
            # choose the most confident detection's name
            chosen = min(detections, key=lambda x: x["distance"])["name"]
            name_history.append(chosen)
            if len(name_history) > consecutive_needed:
                name_history.pop(0)
            # check majority
            if len(name_history) >= consecutive_needed and all(n == name_history[0] for n in name_history):
                if name_history[0] != "unknown":
                    print(f"[{datetime.utcnow().isoformat()}] Welcome, {name_history[0]}!")
                else:
                    print(f"[{datetime.utcnow().isoformat()}] Unknown person detected.")
                # reset history to avoid repeat spam
                name_history = []
        else:
            # decay history
            if name_history:
                name_history.pop(0)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    p = argparse.ArgumentParser(description="Face recognition enroll & verify (standalone)")
    p.add_argument("--mode", choices=["enroll", "verify"], required=True, help="Mode: enroll or verify")
    p.add_argument("--name", type=str, help="Name for enrollment (required for enroll)")
    p.add_argument("--images-dir", type=str, help="Directory of images for enrollment (optional)")
    p.add_argument("--n-images", type=int, default=8, help="Number of images to capture from camera for enroll")
    p.add_argument("--interval", type=float, default=0.7, help="Seconds between auto-captures during enroll")
    p.add_argument("--test-dir", type=str, help="Directory with test images for verify mode")
    p.add_argument("--threshold", type=float, default=0.45, help="Face match threshold (euclidean distance)")
    p.add_argument("--consecutive", type=int, default=3, help="Frames needed in a row to confirm identity")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "enroll":
        enroll_mode(args)
    elif args.mode == "verify":
        verify_mode(args)
