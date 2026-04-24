from collections import Counter
import json


class Vocabulary:
    """
    Vocabulary for image captioning.

    This class converts between words and integer token IDs.

    It is the modern replacement for the caption text handling that the
    original Show, Attend and Tell data pipeline performed implicitly when
    loading preprocessed annotations and dictionaries.
    """

    def __init__(self, freq_threshold=5):
        self.freq_threshold = freq_threshold

        # Special tokens
        self.pad_token = "<pad>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"

        self.itos = {}
        self.stoi = {}

        self._add_special_tokens()

    def _add_special_tokens(self):
        for token in [self.pad_token, self.bos_token, self.eos_token, self.unk_token]:
            idx = len(self.itos)
            self.itos[idx] = token
            self.stoi[token] = idx

    def __len__(self):
        return len(self.itos)

    def build_vocab(self, sentence_list):
        """
        Build vocabulary from a list of captions.

        Args:
            sentence_list: list of strings
        """
        counter = Counter()

        for sentence in sentence_list:
            tokens = self.tokenize(sentence)
            counter.update(tokens)

        for word, freq in counter.items():
            if freq >= self.freq_threshold and word not in self.stoi:
                idx = len(self.itos)
                self.itos[idx] = word
                self.stoi[word] = idx

    def tokenize(self, text):
        """
        Simple whitespace tokenizer.
        You can later replace this with a stronger tokenizer if needed.
        """
        return text.lower().strip().split()

    def numericalize(self, text):
        """
        Convert a caption string into a list of token IDs.

        Format:
        <bos> word1 word2 ... <eos>
        """
        tokens = [self.bos_token]
        tokens.extend(self.tokenize(text))
        tokens.append(self.eos_token)

        return [
            self.stoi.get(token, self.stoi[self.unk_token])
            for token in tokens
        ]

    def decode(self, token_ids):
        """
        Convert token IDs back into a string caption.
        """
        words = []
        for idx in token_ids:
            token = self.itos.get(int(idx), self.unk_token)
            if token in {self.bos_token, self.pad_token}:
                continue
            if token == self.eos_token:
                break
            words.append(token)
        return " ".join(words)

    def to_dict(self):
        return {
            "freq_threshold": self.freq_threshold,
            "itos": self.itos,
            "stoi": self.stoi,
        }

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        vocab = cls(freq_threshold=data.get("freq_threshold", 5))
        vocab.itos = {int(key): value for key, value in data["itos"].items()}
        vocab.stoi = data["stoi"]
        return vocab