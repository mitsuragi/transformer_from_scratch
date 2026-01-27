from collections import Counter


class Vocabulary():
    def __init__(self, min_freq=1):
        self.min_freq = min_freq

        self.token2id = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<CLS>': 2
        }

        self.id2token = {v: k for k, v in self.token2id.items()}
        self.freqs = Counter()

    def build(self, texts, tokenizer):
        for text in texts:
            tokens = tokenizer.tokenize(text)
            self.freqs.update(tokens)

        for token, freq in self.freqs.items():
            if freq >= self.min_freq and token not in self.token2id:
                idx = len(self.token2id)
                self.token2id[token] = idx
                self.id2token[idx] = token

    def __len__(self):
        return len(self.token2id)

    def get(self, token):
        return self.token2id.get(token, self.token2id['<UNK>'])

    def decode(self, ids):
        return [self.id2token.get(i, '<UNK>') for i in ids]
