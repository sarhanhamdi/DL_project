from pathlib import Path

import torch


def save_checkpoint(path, payload):
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	torch.save(payload, path)


def load_checkpoint(path, map_location="cpu"):
	return torch.load(path, map_location=map_location)
