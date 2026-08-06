"""Turn a real corpus into the layout the training code expects.

Produces  root/{real,fake}/*.png  — the layout FolderForensicDataset reads
(data_generator/datasets.py). Two input modes, one output contract:

  parquet   HuggingFace image datasets stored as parquet shards, e.g.
            Hemg/deepfake-and-real-images. Rows carry an encoded image plus a
            class label. No face detection is applied: these corpora are already
            distributed as cropped faces.

  video     FaceForensics++ / Celeb-DF / DFDC style video trees. Samples frames
            at a fixed stride and runs OpenCV Haar face detection, writing the
            largest detected face per frame. Requires the videos themselves,
            which are licence-gated and not shipped with the FF++ repo.

Examples
--------
    # HF parquet corpus (label 0 = Fake, 1 = Real in the Hemg dataset)
    python scripts/extract_faces.py parquet \
        --src /data/hemg_raw --out /data/hemg_faces \
        --limit-per-class 3000 --size 128 --label-names Fake Real

    # FF++ videos, once you have the licensed download
    python scripts/extract_faces.py video \
        --real-dir /data/ffpp/original_sequences \
        --fake-dir /data/ffpp/manipulated_sequences \
        --out /data/ffpp_faces --frames-per-video 8 --size 128

The output is deterministic for a given --seed so a re-extraction reproduces the
same crops, which the audit's reproducibility gate depends on.
"""
from __future__ import annotations
import argparse
import glob
import io
import os
import random
import sys


def _write_png(img, path):
    """img: PIL.Image -> RGB PNG at path."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(path, "PNG")


def _prepare_out(out, classes):
    for c in classes:
        os.makedirs(os.path.join(out, c), exist_ok=True)


# --------------------------------------------------------------------- parquet
def extract_parquet(args):
    import pyarrow.parquet as pq
    from PIL import Image

    shards = sorted(glob.glob(os.path.join(args.src, "*.parquet")))
    if not shards:
        sys.exit(f"no *.parquet under {args.src}")
    print(f"[parquet] {len(shards)} shard(s) in {args.src}")

    # label index -> output directory name. Hemg encodes 0=Fake, 1=Real.
    names = args.label_names
    out_for = {i: ("fake" if n.lower().startswith("fake") else "real")
               for i, n in enumerate(names)}
    _prepare_out(args.out, sorted(set(out_for.values())))

    counts = {v: 0 for v in out_for.values()}
    target = args.limit_per_class

    # These corpora are stored sorted by class (shard 0 of the Hemg set is
    # entirely label 0), so a straight sequential read fills one class and never
    # reaches the other. Walk every shard and stop only when BOTH quotas are met.
    for shard in shards:
        if all(c >= target for c in counts.values()):
            break
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=256):
            cols = batch.column_names
            icol = "image" if "image" in cols else cols[0]
            lcol = "label" if "label" in cols else cols[-1]
            images, labels = batch.column(icol), batch.column(lcol)
            for i in range(batch.num_rows):
                lab = labels[i].as_py()
                cls = out_for.get(lab)
                if cls is None or counts[cls] >= target:
                    continue
                # HF image column is a struct with a 'bytes' field
                cell = images[i].as_py()
                raw = cell.get("bytes") if isinstance(cell, dict) else cell
                if raw is None:
                    continue
                try:
                    img = Image.open(io.BytesIO(raw))
                    img.load()
                except Exception:
                    continue
                if args.size:
                    img = img.resize((args.size, args.size), Image.BICUBIC)
                idx = counts[cls]
                _write_png(img, os.path.join(args.out, cls, f"{idx:06d}.png"))
                counts[cls] += 1
            if all(c >= target for c in counts.values()):
                break
        print(f"  {os.path.basename(shard)} -> {counts}")

    print(f"[parquet] wrote {counts} into {args.out}")
    _summarise(args.out, counts)


# ----------------------------------------------------------------------- video
class _FaceDetector:
    """Largest-face detector.

    Prefers OpenCV's YuNet DNN detector, which is both more accurate than Haar
    on video frames and the only option on OpenCV >= 5, where the Haar
    `CascadeClassifier` is no longer part of the default build. Falls back to
    Haar when YuNet's model file is unavailable.
    """

    def __init__(self, model=None):
        import cv2
        self.cv2 = cv2
        self.yunet = None
        self.cascade = None
        self._wh = None
        model = model or os.environ.get(
            "YUNET_MODEL", "/mnt/sdbData/all_vis_sec/models/yunet.onnx")
        if hasattr(cv2, "FaceDetectorYN_create") and os.path.isfile(model):
            self.model = model
            return
        cascade_path = os.path.join(getattr(cv2, "data", None).haarcascades,
                                    "haarcascade_frontalface_default.xml") \
            if hasattr(cv2, "data") else None
        if cascade_path and hasattr(cv2, "CascadeClassifier"):
            self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade is None or self.cascade.empty():
            sys.exit("no face detector available: install the YuNet model "
                     "(set YUNET_MODEL) or an OpenCV build with Haar cascades")

    def _boxes(self, frame):
        cv2 = self.cv2
        if self.cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        h, w = frame.shape[:2]
        if self.yunet is None or self._wh != (w, h):
            self.yunet = cv2.FaceDetectorYN_create(self.model, "", (w, h), 0.6)
            self._wh = (w, h)
        _, faces = self.yunet.detect(frame)
        return [] if faces is None else [f[:4].astype(int) for f in faces]

    def largest(self, frame, pad=0.25):
        boxes = self._boxes(frame)
        if len(boxes) == 0:
            return None
        x, y, w, h = max(boxes, key=lambda f: int(f[2]) * int(f[3]))
        x, y, w, h = int(x), int(y), int(w), int(h)
        px, py = int(w * pad), int(h * pad)
        H, W = frame.shape[:2]
        x0, y0 = max(0, x - px), max(0, y - py)
        x1, y1 = min(W, x + w + px), min(H, y + h + py)
        if x1 <= x0 or y1 <= y0:
            return None
        return frame[y0:y1, x0:x1]


def _iter_videos(root):
    exts = ("*.mp4", "*.avi", "*.mov", "*.mkv")
    for e in exts:
        yield from glob.glob(os.path.join(root, "**", e), recursive=True)


def extract_video(args):
    import cv2
    from PIL import Image

    det = _FaceDetector()

    _prepare_out(args.out, ["real", "fake"])
    plan = [("real", args.real_dir), ("fake", args.fake_dir)]
    counts = {"real": 0, "fake": 0}
    target = args.limit_per_class

    for cls, src in plan:
        if not src:
            print(f"[video] no --{cls}-dir given, skipping")
            continue
        vids = sorted(_iter_videos(src))
        # Interleave manipulation methods so a per-class cap does not take every
        # crop from whichever method happens to sort first (FF++ has five).
        random.Random(args.seed).shuffle(vids)
        print(f"[video] {cls}: {len(vids)} video(s) under {src}")
        for vp in vids:
            if counts[cls] >= target:
                break
            cap = cv2.VideoCapture(vp)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            if total <= 0:
                cap.release()
                continue
            stride = max(1, total // max(1, args.frames_per_video))
            taken = 0
            for fi in range(0, total, stride):
                if taken >= args.frames_per_video or counts[cls] >= target:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, frame = cap.read()
                if not ok:
                    continue
                face = det.largest(frame)
                if face is None or face.size == 0:
                    continue
                face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(face)
                if args.size:
                    img = img.resize((args.size, args.size), Image.BICUBIC)
                _write_png(img, os.path.join(args.out, cls,
                                             f"{counts[cls]:06d}.png"))
                counts[cls] += 1
                taken += 1
            cap.release()
        print(f"  {cls}: {counts[cls]} crops")

    print(f"[video] wrote {counts} into {args.out}")
    _summarise(args.out, counts)


def _summarise(out, counts):
    """Write a manifest so the audit can see how the corpus was built."""
    import json
    import time
    meta = {
        "out": os.path.abspath(out),
        "counts": counts,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": " ".join(sys.argv),
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if min(counts.values()) == 0:
        sys.exit("ERROR: a class ended up empty — check --src / --label-names")
    ratio = max(counts.values()) / max(1, min(counts.values()))
    if ratio > 1.2:
        print(f"  WARNING: class imbalance {counts} ({ratio:.2f}x)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", required=True, help="output root")
    common.add_argument("--size", type=int, default=128,
                        help="square resize; 0 keeps native size")
    common.add_argument("--limit-per-class", type=int, default=3000)
    common.add_argument("--seed", type=int, default=1337)

    p = sub.add_parser("parquet", parents=[common])
    p.add_argument("--src", required=True, help="dir of *.parquet shards")
    p.add_argument("--label-names", nargs="+", default=["Fake", "Real"],
                   help="class names by label index (Hemg: 0=Fake 1=Real)")

    v = sub.add_parser("video", parents=[common])
    v.add_argument("--real-dir", default=None)
    v.add_argument("--fake-dir", default=None)
    v.add_argument("--frames-per-video", type=int, default=8)

    args = ap.parse_args()
    if args.mode == "parquet":
        extract_parquet(args)
    else:
        extract_video(args)


if __name__ == "__main__":
    main()
