from argparse import ArgumentParser
from pathlib import Path

from captioning.data.coco import load_coco_captions
from captioning.data.vocab import Vocabulary


def parse_args():
	parser = ArgumentParser(description="Preprocess COCO-style captions for captioning")
	parser.add_argument("--images-dir", required=True)
	parser.add_argument("--annotations-path", required=True)
	parser.add_argument("--output-dir", default="data/processed")
	parser.add_argument("--freq-threshold", type=int, default=5)
	return parser.parse_args()


def main():
	args = parse_args()
	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)

	dataframe = load_coco_captions(args.images_dir, args.annotations_path)
	vocabulary = Vocabulary(freq_threshold=args.freq_threshold)
	vocabulary.build_vocab(dataframe["caption"].tolist())

	dataframe.to_csv(output_dir / "captions.csv", index=False)
	vocabulary.save(output_dir / "vocab.json")

	print(f"Saved {len(dataframe)} rows to {output_dir / 'captions.csv'}")
	print(f"Saved vocabulary of size {len(vocabulary)} to {output_dir / 'vocab.json'}")


if __name__ == "__main__":
	main()
