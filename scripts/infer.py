from argparse import ArgumentParser
from pathlib import Path

import torch
from PIL import Image

from captioning.data.transforms import get_val_transforms
from captioning.data.vocab import Vocabulary
from captioning.inference.beam_search import beam_search_decode
from captioning.inference.generate import greedy_decode
from captioning.models.captioner import CaptioningModel
from captioning.utils.checkpoint import load_checkpoint


def parse_args():
	parser = ArgumentParser(description="Run image caption inference")
	parser.add_argument("--checkpoint", required=True)
	parser.add_argument("--vocab", required=True)
	parser.add_argument("--image", required=True)
	parser.add_argument("--beam-size", type=int, default=3)
	parser.add_argument("--max-len", type=int, default=20)
	parser.add_argument("--use-beam-search", action="store_true")
	return parser.parse_args()


def load_model(checkpoint_path, vocab_size):
	checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
	hparams = checkpoint.get("model_hparams", {})
	model = CaptioningModel(
		vocab_size=vocab_size,
		embed_dim=hparams.get("embed_dim", 256),
		hidden_dim=hparams.get("hidden_dim", 512),
	)
	model.load_state_dict(checkpoint["model_state_dict"])
	return model


def main():
	args = parse_args()
	device = "cuda" if torch.cuda.is_available() else "cpu"

	vocab = Vocabulary.load(args.vocab)
	model = load_model(args.checkpoint, len(vocab)).to(device)

	image = Image.open(args.image).convert("RGB")
	image_tensor = get_val_transforms()(image)

	if args.use_beam_search:
		caption, _ = beam_search_decode(
			model=model,
			image=image_tensor,
			vocab=vocab,
			beam_size=args.beam_size,
			max_len=args.max_len,
			device=device,
		)
	else:
		caption, _ = greedy_decode(
			model=model,
			image=image_tensor,
			vocab=vocab,
			max_len=args.max_len,
			device=device,
		)

	print(caption)


if __name__ == "__main__":
	main()
