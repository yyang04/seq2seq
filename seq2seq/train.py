import torch
import torch.nn as nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pt'):
        """
        参数:
            patience (int): 验证损失不再改善后等待的epoch数
            verbose (bool): 是否打印早停信息
            delta (float): 认为有改善的最小变化值
            path (str): 模型保存路径
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss



def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=25, patience=7, device='cuda'):
    """
    通用模型训练函数

    参数:
        model: 要训练的模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        criterion: 损失函数
        optimizer: 优化器
        num_epochs: 最大训练轮数
        patience: 早停耐心值
        device: 训练设备 ('cuda' 或 'cpu')

    返回:
        model: 训练好的模型
        train_loss_history: 训练损失历史
        val_loss_history: 验证损失历史
    """

    early_stopping = EarlyStopping(patience=patience, verbose=True, path='best_model.pt')

    train_loss_history = []
    val_loss_history = []

    model = model.to(device)
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for inputs, teacher_forcing, labels in train_loader:
            inputs = inputs.to(device)
            teacher_forcing = teacher_forcing.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs, teacher_forcing)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)
        train_loss_history.append(epoch_train_loss)

        model.eval()
        running_val_loss = 0.0

        with torch.no_grad():
            for inputs, teacher_forcing, labels in val_loader:
                inputs = inputs.to(device)
                teacher_forcing = teacher_forcing.to(device)
                labels = labels.to(device)

                outputs = model(inputs, teacher_forcing)
                loss = criterion(outputs, labels)

                running_val_loss += loss.item() * inputs.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_loss_history.append(epoch_val_loss)

        print(f'Epoch {epoch + 1}/{num_epochs} - Train Loss: {epoch_train_loss:.6f}, Val Loss: {epoch_val_loss:.6f}')

        early_stopping(epoch_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    model.load_state_dict(torch.load('best_model.pt'))
    return model, train_loss_history, val_loss_history


# 示例使用方式
if __name__ == "__main__":
    # 1. 定义你的模型、数据集和数据加载器
    # model = YourModel()
    # train_dataset = YourDataset(...)
    # val_dataset = YourDataset(...)
    # train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    # val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # 2. 定义损失函数和优化器
    # criterion = nn.CrossEntropyLoss()
    # optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 3. 训练模型
    # trained_model, train_history, val_history = train_model(
    #     model=model,
    #     train_loader=train_loader,
    #     val_loader=val_loader,
    #     criterion=criterion,
    #     optimizer=optimizer,
    #     num_epochs=100,
    #     patience=10,
    #     device='cuda'  # 或 'cpu'
    # )

    nn.CrossEntropyLoss()

    pass