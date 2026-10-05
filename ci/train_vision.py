"""Train the damage / part segmentation network on drawn images and export numpy weights + docs/vision_eval.json.

    pip install torch && python -m ci.train_vision

Baseline for damage: no learning at all, flag car pixels much darker or brighter than the part's median colour.
"""
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import vision


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())


class Net(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.e1, self.e2, self.mid = block(3, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.d2, self.d1 = block(6 * c, 2 * c), block(3 * c, c)
        self.head = nn.Conv2d(c, 7, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        m = self.mid(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([F.interpolate(m, scale_factor=2), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2), e1], 1))
        return self.head(d1)


def export(net):
    """Sequential indices 0 and 2 are the two convolutions of a block; rename them 0 and 1 for the numpy forward pass."""
    out = {}
    for k, v in net.state_dict().items():
        name, idx, kind = k.rsplit(".", 2) if k.count(".") == 2 else (k.split(".")[0], None, k.split(".")[1])
        out[f"{name}.{int(idx) // 2}.{kind}" if idx is not None else f"{name}.{kind}"] = v.cpu().numpy().astype(np.float32)
    return out


def dataset(n, seed):
    rng = np.random.default_rng(seed)
    items = [vision.synth(rng) for _ in range(n)]
    return (np.stack([i[0] for i in items]), np.stack([i[1] for i in items]), np.stack([i[2] for i in items]), [i[3] for i in items])


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def baseline_damage(img, part):
    """Pixels on the car whose brightness is far from their part's median."""
    grey = img.mean(axis=2)
    out = np.zeros(part.shape, bool)
    for cls in range(1, 6):
        m = part == cls
        if m.any():
            out |= m & (np.abs(grey - np.median(grey[m])) > 45)
    return out


def main(n_train=3000, n_test=400, epochs=14):
    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    x, parts, dmg, _ = dataset(n_train, 1)
    xt = torch.tensor(x).permute(0, 3, 1, 2).float().div(255)
    pt, dt = torch.tensor(parts).long(), torch.tensor(dmg).float()
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (n_train // 32 + 1))
    t0 = time.time()
    for ep in range(epochs):
        perm, total = torch.randperm(n_train), 0.0
        for i in range(0, n_train, 32):
            idx = perm[i:i + 32]
            out = net(xt[idx].to(dev))
            loss = F.cross_entropy(out[:, :6], pt[idx].to(dev)) + F.binary_cross_entropy_with_logits(out[:, 6], dt[idx].to(dev), pos_weight=torch.tensor(4.0, device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        print(f"epoch {ep + 1}: loss {total / (n_train // 32 + 1):.4f}", flush=True)
    w = export(net.cpu())
    np.savez_compressed(vision.WEIGHTS, **w)
    # check: the numpy forward pass reproduces PyTorch
    x_te = dataset(4, 99)[0]
    with torch.no_grad():
        ref = net(torch.tensor(x_te).permute(0, 3, 1, 2).float().div(255)).numpy()
    for i in range(4):
        _, dp = vision.forward(x_te[i], w)
        assert np.allclose(dp, 1 / (1 + np.exp(-ref[i, 6])), atol=1e-3), "numpy and torch disagree"
    evaluate(w, {"n_train": n_train, "train_seconds": round(time.time() - t0), "device": dev}, n_test)


def evaluate(w, info, n_test=400):
    x_te, p_te, d_te, truth = dataset(n_test, 99)
    d_iou, b_iou, p_acc, sev_err, sev_base, found, expected, extra, low_conf_wrong, low_conf_n, conf_ok_wrong, conf_ok_n = [], [], [], [], [], 0, 0, 0, 0, 0, 0, 0
    mean_sev = float(np.mean([t["severity"] for ts in truth for t in ts]))
    _ = truth
    for i in range(n_test):
        f, part, dp = vision.findings(x_te[i], w)
        d_iou.append(iou(dp > 0.5, d_te[i]) if d_te[i].any() or (dp > 0.5).any() else 1.0)
        b = baseline_damage(x_te[i], p_te[i])                      # the baseline is even given the true part map
        b_iou.append(iou(b, d_te[i]) if d_te[i].any() or b.any() else 1.0)
        p_acc.append(float((part == p_te[i]).mean()))
        want = {vision.PARTS[c]: {"severity": float((d_te[i] & (p_te[i] == c)).sum() / max(1, (p_te[i] == c).sum()))}
                for c in range(1, 6) if (d_te[i] & (p_te[i] == c)).sum() >= vision.MIN_PIXELS}          # any part with real damage on it, spill-over included
        got = {g["object_class"]: g for g in f}
        expected += len(want)
        found += len(want.keys() & got.keys())
        extra += len(got.keys() - want.keys())
        for k in want.keys() & got.keys():
            sev_err.append(abs(got[k]["severity"] - want[k]["severity"]))
            sev_base.append(abs(mean_sev - want[k]["severity"]))
        for k, g in got.items():
            wrong = k not in want
            if g["confidence"] < vision.LOW_CONFIDENCE:
                low_conf_n += 1
                low_conf_wrong += wrong
            else:
                conf_ok_n += 1
                conf_ok_wrong += wrong
    m = {"version": vision.VERSION, **info, "n_test": n_test, "parameters": int(sum(v.size for v in w.values())),
         "model": {"damage_iou": round(float(np.mean(d_iou)), 3), "part_pixel_accuracy": round(float(np.mean(p_acc)), 3), "damaged_parts_found": f"{found}/{expected}",
                   "false_findings": extra, "severity_mae": round(float(np.mean(sev_err)), 4)},
         "baseline": {"name": "brightness far from the part's median (given the true part map)", "damage_iou": round(float(np.mean(b_iou)), 3), "severity_mae_constant_guess": round(float(np.mean(sev_base)), 4)},
         "confidence": {"threshold": vision.LOW_CONFIDENCE, "low_confidence_findings": low_conf_n, "of_which_false": low_conf_wrong, "confident_findings": conf_ok_n, "confident_of_which_false": conf_ok_wrong}}
    out = pathlib.Path(__file__).resolve().parent.parent / "docs" / "vision_eval.json"
    out.write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    import sys
    if "--eval-only" in sys.argv:      # re-score the committed weights without retraining
        prior = json.loads((pathlib.Path(__file__).resolve().parent.parent / "docs" / "vision_eval.json").read_text())
        evaluate(dict(np.load(vision.WEIGHTS)), {k: prior[k] for k in ("n_train", "train_seconds", "device")})
    else:
        main()
