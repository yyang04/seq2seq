import random
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch


def generate_dataset(N=50000):
    data = []
    for _ in range(N):
        num1 = random.randint(1, 999)
        num2 = random.randint(1, 999)
        while num1 + num2 >= 1000:
            num1 = random.randint(1, 999)
            num2 = random.randint(1, 999)
        input_str = f"{num1}+{num2}"
        output = f"{num1 + num2}"
        data.append((input_str, output))
    df = pd.DataFrame(data, columns=['Input', 'Output'])
    return df

class AdditionDataset(Dataset):
    def __init__(self, df):
        self.df = df
        self.char2idx = {'<pad>': 0, '<sos>': 1, '<eos>': 2}
        self.idx2char = {0: '<pad>', 1: '<sos>', 2: '<eos>'}
        self.n_chars = 3
        self.add_word('0123456789+')

    def add_word(self, word):
        for char in word:
            if char not in self.char2idx:
                self.char2idx[char] = self.n_chars
                self.idx2char[self.n_chars] = char
                self.n_chars += 1

    def sentence_to_indices(self, sentence):
        return [self.char2idx[char] for char in sentence]

    def indices_to_sentence(self, indices):
        return ''.join([self.idx2char[idx] for idx in indices if idx not in [0, 1, 2]])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        input_str, output = self.df.iloc[idx]

        input  = self.sentence_to_indices(input_str)
        target = self.sentence_to_indices(output) + [self.char2idx['<eos>']]
        target_teacher_forcing = [self.char2idx['<sos>']] + self.sentence_to_indices(output)
        return torch.tensor(input, dtype=torch.long), torch.tensor(target_teacher_forcing, dtype=torch.long), torch.tensor(target, dtype=torch.long)


def collate_fn(batch):
    problems, solutions, solutions_teacher_forcing = zip(*batch)
    problems = nn.utils.rnn.pad_sequence(problems, batch_first=True, padding_value=0)
    solutions = nn.utils.rnn.pad_sequence(solutions, batch_first=True, padding_value=0)
    solutions_teacher_forcing = nn.utils.rnn.pad_sequence(solutions_teacher_forcing, batch_first=True, padding_value=0)
    return problems, solutions, solutions_teacher_forcing


if __name__ == '__main__':
    print(AdditionDataset(generate_dataset())[2])