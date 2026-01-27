from data_processing import WordTokenizer
from vocabulary import Vocabulary
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import pandas as pd
import os

class NewsDataset(Dataset):
    def __init__(
        self,
        path_to_csv,
        tokenizer,
        vocab,
        max_len=256
    ):
        df = pd.read_csv(path_to_csv)
        self.texts = df['text'].tolist()
        self.labels = df['label'].tolist() 
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.max_len = max_len

        self.pad_id = vocab.get('<PAD>')
        self.cls_id = vocab.get('<CLS>')

    def __len__(self):
        return len(self.texts)

    def encode(self, text):
        tokens = self.tokenizer.tokenize(text)

        tokens = ['<CLS>'] + tokens

        ids = [
            self.vocab.get(token) for token in tokens
        ]

        ids = ids[:self.max_len]

        attention_mask = [1]*len(ids)

        pad_len = self.max_len - len(ids)
        if pad_len > 0:
            ids += [self.pad_id] * pad_len
            attention_mask += [0] * pad_len

        return ids, attention_mask

    def __getitem__(self, idx):
        ids, mask = self.encode(self.texts[idx])
        label = self.labels[idx]

        return {
            'input_ids': torch.tensor(ids, dtype=torch.long),
            'attention_mask': torch.tensor(mask, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }

def get_dataloaders(root_dir, batch_size, max_len, num_workers):
    if not os.path.exists(root_dir):
        raise FileNotFoundError(f'Директория {root_dir} отсутствует')

    tokenizer = WordTokenizer()
    vocab = Vocabulary()
    df = pd.read_csv(os.path.join(root_dir, 'train.csv'))
    vocab.build(df['text'], tokenizer)

    train_dataset = NewsDataset(os.path.join(root_dir, 'train.csv'), tokenizer, vocab, max_len)
    eval_dataset = NewsDataset(os.path.join(root_dir, 'eval.csv'), tokenizer, vocab, max_len)
    test_dataset = NewsDataset(os.path.join(root_dir, 'test.csv'), tokenizer, vocab, max_len)

    train_dataloader = DataLoader(train_dataset,
                                  batch_size=batch_size,
                                  shuffle=True,
                                  num_workers=num_workers)
    eval_dataloader = DataLoader(eval_dataset,
                                  batch_size=batch_size,
                                  shuffle=False,
                                  num_workers=num_workers)
    test_dataloader = DataLoader(test_dataset,
                                  batch_size=batch_size,
                                  shuffle=False,
                                  num_workers=num_workers)

    return {
        'train': train_dataloader,
        'eval': eval_dataloader,
        'test': test_dataloader,
        'vocab': vocab
    } 


if __name__ == '__main__':

    tokenizer = WordTokenizer()
    vocab = Vocabulary(min_freq=2)
    df = pd.read_csv('input/train.csv')
    texts = df['text'].tolist()
    labels = df['label'].tolist()
    vocab.build(df['text'], tokenizer)

    dataset = NewsDataset(
        'input/train.csv',
        tokenizer,
        vocab,
        max_len=256
    )

    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    batch = next(iter(loader))

    print(batch['input_ids'].shape)
    print(batch['attention_mask'].shape)
    print(batch['label'].shape)
