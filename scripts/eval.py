from argparse import ArgumentParser

import torch

from captioning.data.coco import load_coco_captions
from captioning.data.datasets import CaptionDataset
from captioning.data.transforms import get_val_transforms
from captioning.data.vocab import Vocabulary
from captioning.models.captioner import CaptioningModel
from captioning.training.evaluator import Evaluator
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


def parse_args():
	parser = ArgumentParser(description="Evaluate captioning loss on a validation split")
	parser.add_argument("--images-dir", required=True)
	parser.add_argument("--annotations-path", required=True)
	parser.add_argument("--checkpoint", required=True)
	parser.add_argument("--vocab", required=True)
	parser.add_argument("--batch-size", type=int, default=8)
	return parser.parse_args()


def main():
	args = parse_args()
	device = "cuda" if torch.cuda.is_available() else "cpu"

	dataframe = load_coco_captions(args.images_dir, args.annotations_path)
	vocab = Vocabulary.load(args.vocab)
	dataset = CaptionDataset(dataframe, vocab, transform=get_val_transforms())

	def collate_fn(batch):
		images = torch.stack([item[0] for item in batch])
		captions = pad_sequence(
			[item[1] for item in batch],
			batch_first=True,
			padding_value=vocab.stoi[vocab.pad_token],
		)
		return images, captions

	loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

	checkpoint = torch.load(args.checkpoint, map_location="cpu")
	hparams = checkpoint.get("model_hparams", {})
	model = CaptioningModel(
		vocab_size=len(vocab),
		embed_dim=hparams.get("embed_dim", 256),
		hidden_dim=hparams.get("hidden_dim", 512),
	).to(device)
	model.load_state_dict(checkpoint["model_state_dict"])

	evaluator = Evaluator(model=model, vocab=vocab, device=device, criterion=torch.nn.CrossEntropyLoss(ignore_index=vocab.stoi[vocab.pad_token]))
	val_loss = evaluator.validate_one_epoch(loader)
	print(f"val_loss: {val_loss:.4f}")


if __name__ == "__main__":
	main()
