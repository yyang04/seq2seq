import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import math
from torch.utils.data import Dataset, DataLoader

# 设置随机种子以确保可重复性
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 词汇表定义
class Vocabulary:
    def __init__(self):
        self.char2idx = {'<pad>': 0, '<sos>': 1, '<eos>': 2}
        self.idx2char = {0: '<pad>', 1: '<sos>', 2: '<eos>'}
        self.n_chars = 3

    def add_word(self, word):
        for char in word:
            if char not in self.char2idx:
                self.char2idx[char] = self.n_chars
                self.idx2char[self.n_chars] = char
                self.n_chars += 1

    def add_sentence(self, sentence):
        for char in sentence:
            self.add_word(char)

    def sentence_to_indices(self, sentence):
        return [self.char2idx[char] for char in sentence]

    def indices_to_sentence(self, indices):
        return ''.join([self.idx2char[idx] for idx in indices if idx not in [0, 1, 2]])


def generate_math_problem(max_value=100):
    is_addition = random.random() > 0.5

    if is_addition:
        a = random.randint(-max_value, max_value)
        b = random.randint(-max_value, max_value)
        result = a + b
        problem = f"{a}+{b}"
    else:
        a = random.randint(-max_value, max_value)
        b = random.randint(-max_value, max_value)
        result = a - b
        problem = f"{a}-{b}"

    result_str = f"{result}"
    return problem, result_str



# 创建词汇表
vocab = Vocabulary()
vocab.add_sentence('0123456789+-')


# 位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # 形状变为 (1, max_len, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # x 的形状是 (batch_size, seq_len, d_model)
        # 我们需要将位置编码扩展到与 x 相同的 batch_size
        x = x + self.pe[:, :x.size(1), :]
        return x


# Transformer 模型
class MathTransformer(nn.Module):
    def __init__(self, ntoken, d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout=0.1):
        super(MathTransformer, self).__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(ntoken, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        self.fc_out = nn.Linear(d_model, ntoken)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None, src_key_padding_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        # 嵌入和位置编码
        src = self.embedding(src) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)

        tgt = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt = self.pos_encoder(tgt)

        # 使用 batch_first=True，所以不需要调整维度
        # Transformer 期望 (batch_size, seq_len, d_model)

        # 生成目标掩码
        if tgt_mask is None:
            tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(device)

        # Transformer
        output = self.transformer(
            src, tgt,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )

        # 线性层输出
        output = self.fc_out(output)
        return output

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask


# 数据生成器（支持负数）


# 数据集类
class MathDataset(Dataset):
    def __init__(self, num_samples=10000, max_value=100):
        self.num_samples = num_samples
        self.max_value = max_value
        self.problems = []
        self.solutions = []

        for _ in range(num_samples):
            problem, solution = generate_math_problem(max_value)
            self.problems.append(problem)
            self.solutions.append(solution)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        problem = self.problems[idx]
        solution = self.solutions[idx]

        problem_idx = []
        for c in problem:
            problem_idx.append(vocab.char2idx[c])
        solution_idx = [vocab.char2idx['<sos>']]

        for c in solution:
            solution_idx.append(vocab.char2idx[c])
        solution_idx.append(vocab.char2idx['<eos>'])
        return torch.tensor(problem_idx, dtype=torch.long), torch.tensor(solution_idx, dtype=torch.long)


def collate_fn(batch):
    problems, solutions = zip(*batch)
    problems_padded = nn.utils.rnn.pad_sequence(problems, batch_first=True, padding_value=0)
    solutions_padded = nn.utils.rnn.pad_sequence(solutions, batch_first=True, padding_value=0)
    return problems_padded, solutions_padded


def train(model, dataloader, optimizer, criterion, clip):
    model.train()
    epoch_loss = 0
    for i, (src, trg) in enumerate(dataloader):
        src, trg = src.to(device), trg.to(device)

        optimizer.zero_grad()

        # 准备输入和目标
        tgt_input = trg[:, :-1]
        tgt_output = trg[:, 1:].contiguous().view(-1)

        # 创建目标掩码
        tgt_mask = model.generate_square_subsequent_mask(tgt_input.size(1)).to(device)

        # 前向传播
        output = model(src, tgt_input, tgt_mask=tgt_mask)
        output = output.contiguous().view(-1, output.size(-1))

        loss = criterion(output, tgt_output)

        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


# 评估函数
def evaluate(model, dataloader, criterion):
    model.eval()
    epoch_loss = 0

    with torch.no_grad():
        for i, (src, trg) in enumerate(dataloader):
            src, trg = src.to(device), trg.to(device)

            # 准备输入和目标
            tgt_input = trg[:, :-1]
            tgt_output = trg[:, 1:].contiguous().view(-1)

            # 创建目标掩码
            tgt_mask = model.generate_square_subsequent_mask(tgt_input.size(1)).to(device)

            # 前向传播
            output = model(src, tgt_input, tgt_mask=tgt_mask)
            output = output.contiguous().view(-1, output.size(-1))

            loss = criterion(output, tgt_output)

            epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


# 推理函数
def predict(model, problem_str):
    model.eval()

    # 将问题转换为索引
    problem_idx = []
    for c in problem_str:
        if c == '-':  # 负号
            problem_idx.append(vocab.char2idx['-'])
        else:
            problem_idx.append(vocab.char2idx[c])

    src = torch.tensor(problem_idx, dtype=torch.long).unsqueeze(0).to(device)

    # 初始化解码器输入（<sos>）
    tgt = torch.tensor([[vocab.char2idx['<sos>']]], dtype=torch.long).to(device)

    decoded_chars = []

    for _ in range(15):  # 最大输出长度限制
        # 创建目标掩码
        tgt_mask = model.generate_square_subsequent_mask(tgt.size(1)).to(device)

        # 前向传播
        output = model(src, tgt, tgt_mask=tgt_mask)

        # 获取最后一个时间步的输出
        next_token = output[:, -1, :].argmax(1).item()

        # 如果遇到<eos>则停止
        if next_token == vocab.char2idx['<eos>']:
            break

        # 将索引转换为字符
        decoded_char = vocab.idx2char[next_token]
        decoded_chars.append(decoded_char)

        # 将预测的token添加到目标序列中
        next_token_tensor = torch.tensor([[next_token]], dtype=torch.long).to(device)
        tgt = torch.cat([tgt, next_token_tensor], dim=1)

    return ''.join(decoded_chars)


# 主函数
def main():
    # 超参数
    D_MODEL = 16
    NHEAD = 2
    NUM_ENCODER_LAYERS = 1
    NUM_DECODER_LAYERS = 1
    DIM_FEEDFORWARD = 16
    DROPOUT = 0.1
    BATCH_SIZE = 64
    N_EPOCHS = 100
    CLIP = 1.0
    LEARNING_RATE = 0.001

    # 创建数据集和数据加载器
    train_dataset = MathDataset(num_samples=10000, max_value=1000)
    val_dataset = MathDataset(num_samples=1000, max_value=1000)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # 初始化模型
    model = MathTransformer(ntoken=vocab.n_chars,
                            d_model=D_MODEL,
                            nhead=NHEAD,
                            num_encoder_layers=NUM_ENCODER_LAYERS,
                            num_decoder_layers=NUM_DECODER_LAYERS,
                            dim_feedforward=DIM_FEEDFORWARD,
                            dropout=DROPOUT).to(device)

    # 定义优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略填充值

    # 训练循环
    best_val_loss = float('inf')

    for epoch in range(N_EPOCHS):
        train_loss = train(model, train_loader, optimizer, criterion, CLIP)
        val_loss = evaluate(model, val_loader, criterion)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'transformer_math_model.pt')

        print(f'Epoch: {epoch + 1:02} | Train Loss: {train_loss:.3f} | Val Loss: {val_loss:.3f}')
    print("训练完成!")


# Playground函数 - 方便您测试模型
class MathSolver:
    def __init__(self, model_path=None):
        # 初始化模型
        self.vocab = vocab
        self.model = MathTransformer(
            ntoken=vocab.n_chars,
            d_model=16,
            nhead=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=16,
            dropout=0.1
        )

        # 加载训练好的权重
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=device))

        self.model.to(device)
        self.model.eval()

    def solve(self, problem_str):
        """解决数学问题，例如: '10+20' 或 '50-25'"""
        try:
            # 验证输入格式
            if '+' not in problem_str and '-' not in problem_str:
                return "错误: 输入必须包含 '+' 或 '-'"

            # 进行预测
            result = predict(self.model, problem_str)
            return result
        except Exception as e:
            return f"错误: {str(e)}"


# 如果直接运行此脚本，则训练模型
if __name__ == '__main__':
    # 训练模型
    main()

    # 创建并使用playground
    solver = MathSolver('transformer_math_model.pt')

    # 测试一些例子
    test_cases = ['10+20', '50-25', '100+200', '999-99', '10-20', '5-10']

    for case in test_cases:
        result = solver.solve(case)
        print(f"{case} = {result}")