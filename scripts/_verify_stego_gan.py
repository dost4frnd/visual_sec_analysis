"""Verify the stego fusion+GAN gain across seeds before it goes in the paper.

A single-seed +0.165 on a task where every other model sits at chance is exactly
the shape of a fluke, so this re-runs fusion with and without GAN augmentation at
three seeds and reports the paired difference.

**Resumable.** This host reboots unpredictably and has already killed two runs of
this sweep, so each cell is appended to results/stego_gan_check.json as soon as it
finishes and completed cells are skipped on restart — just re-run after an
interruption. Scratch checkpoints live under results/ rather than /tmp so they
survive a reboot too.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.train import train

ROOT = "/mnt/sdbData/all_vis_sec/datasets/ffpp_faces"
SEEDS = [1337, 2024, 7]
LR = 3e-4          # the lr the sweep selected for stego fusion+GAN
SCRATCH = os.path.join("results", "_scratch_stego_gan")
STATE = os.path.join("results", "stego_gan_check.json")


def _load():
    if os.path.isfile(STATE):
        with open(STATE) as f:
            return {(r["seed"], r["gan"]): r for r in json.load(f).get("runs", [])}
    return {}


def _save(done):
    out = {"seeds": SEEDS, "lr": LR,
           "runs": sorted(done.values(), key=lambda r: (r["seed"], r["gan"]))}
    deltas = [done[(s, True)]["roc_auc"] - done[(s, False)]["roc_auc"]
              for s in SEEDS if (s, True) in done and (s, False) in done]
    if deltas:
        out.update(deltas=deltas, mean_delta=sum(deltas) / len(deltas),
                   spread=max(deltas) - min(deltas),
                   all_same_sign=bool(all(d > 0 for d in deltas)
                                      or all(d < 0 for d in deltas)))
    with open(STATE, "w") as f:
        json.dump(out, f, indent=2)
    return out


done = _load()
print("resuming: {}/{} cells already done".format(len(done), 2 * len(SEEDS)),
      flush=True)

for seed in SEEDS:
    for gan in (False, True):
        if (seed, gan) in done:
            print("  skip seed {} gan={} (auc {:.4f})".format(
                seed, gan, done[(seed, gan)]["roc_auc"]), flush=True)
            continue
        tag = "fusion+GAN" if gan else "fusion"
        print("\n=== stego / {} / seed {} ===".format(tag, seed), flush=True)
        _, m = train("fusion", task="stego", source="faceforensics", root=ROOT,
                     epochs=15, n=8000, size=64, lr=LR, seed=seed,
                     gan_augment=gan,
                     out_dir=os.path.join(SCRATCH, "{}_{}".format(tag, seed)))
        done[(seed, gan)] = dict(seed=seed, gan=gan, roc_auc=m.get("roc_auc"),
                                 accuracy=m.get("accuracy"), f1=m.get("f1"),
                                 gan_trained=m["provenance"].get("gan_trained"))
        _save(done)
        print("  -> auc={:.4f}".format(m.get("roc_auc")), flush=True)

out = _save(done)
print("\n" + "=" * 58)
print("{:>6}  {:>10}  {:>12}  {:>9}".format("seed", "fusion", "fusion+GAN", "delta"))
for s in SEEDS:
    a, b = done[(s, False)]["roc_auc"], done[(s, True)]["roc_auc"]
    print("{:>6}  {:>10.4f}  {:>12.4f}  {:>+9.4f}".format(s, a, b, b - a))
print("-" * 58)
print("mean {:+.4f}   min {:+.4f}   max {:+.4f}   spread {:.4f}   same sign {}".format(
    out["mean_delta"], min(out["deltas"]), max(out["deltas"]), out["spread"],
    out["all_same_sign"]))
print("VERIFY_DONE", flush=True)
