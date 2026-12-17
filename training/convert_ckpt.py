"""
Converts a PyTorch-Lightning .ckpt into a plain state_dict (model.pth).
This removes PyTorch-Lightning dependency.

Usage:
    python convert_ckpt.py path/to/best.ckpt path/to/model.pth --prefix model.

--prefix is the attribute name of the network inside your LightningModule
(e.g. self.model = UNet(...)  ->  prefix "model."; self.net = ...  ->  "net.").
The script prints the prefixes it finds if you are unsure.
"""

import argparse
from collections import Counter

import torch

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--prefix", default="model.")
args = ap.parse_args()

ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
sd = ckpt.get("state_dict", ckpt)

prefixes = Counter(k.split(".")[0] + "." for k in sd)
print("top-level prefixes in checkpoint:", dict(prefixes))

clean = {k[len(args.prefix) :]: v for k, v in sd.items() if k.startswith(args.prefix)}
if not clean:
    raise SystemExit(
        f"No keys start with '{args.prefix}'. Pick one of the prefixes above with --prefix."
    )

torch.save(clean, args.out)
print(f"saved {len(clean)} tensors -> {args.out}")
