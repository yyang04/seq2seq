import torch
import numpy as np
import random
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

def set_seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed_everything()

def generate_dataset(N=50000):
    data = []
    for _ in range(N):
        num1 = random.randint(1, 999)
        num2 = random.randint(1, 999)
        while num1 + num2 >= 1000:
            num1 = random.randint(1, 999)
            num2 = random.randint(1, 999)

        input_str = f"{num1}+{num2}"
        output = num1 + num2
        data.append((input_str, output))
    df = pd.DataFrame(data, columns=['Input', 'Output'])
    return df

df = generate_dataset()
print(df.head())



class AdditionDataset(Dataset):
    def __init__(self, df):
        self.df = df
        # Dictionaries mapping characters to numbers, adding '#' as a padding symbol
        self.input_char_to_int = {
            '0': 0, '1': 1, '2': 2, '3': 3, '4': 4,
            '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
            '+': 10, '#': 11
        }
        self.output_char_to_int = {
            '0': 0, '1': 1, '2': 2, '3': 3, '4': 4,
            '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
            '#': 10
        }
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # Extract input and output data
        input_str, output = self.df.iloc[idx]
        input_data  = [self.input_char_to_int[char] for char in input_str]
        output_data = [self.output_char_to_int[char] for char in str(output)]

        # Pad input data to 7 characters, and output data to 4 characters
        input_data  += [self.input_char_to_int['#']] * (7 - len(input_data))   # Input is 7 characters
        output_data += [self.output_char_to_int['#']] * (4 - len(output_data)) # Output is up to 4 characters
        return torch.tensor(input_data, dtype=torch.long), torch.tensor(output_data, dtype=torch.long)

# Create an instance of the Dataset
addition_dataset = AdditionDataset(df)
# Set up DataLoader
batch_size = 2048
addition_dataloader = DataLoader(addition_dataset, batch_size=batch_size, shuffle=True)


# Encoder Definition
import torch
import torch.nn as nn
import torch.optim as optim

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, n_layers):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)  # Embedding layer
        self.rnn = nn.LSTM(emb_dim, hidden_dim, n_layers, batch_first=True)  # RNN layer

    def forward(self, src):
        embedded = self.embedding(src)  # Convert input tokens to embeddings
        output, (hidden, cell) = self.rnn(embedded)  # Forward pass through RNN

        # In LSTM, h_n and c_n store the hidden state and cell state of the last time step, respectively.
        # For more information, you can check the PyTorch documentation for LSTM
        # at: https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html
        return hidden


# Decoder Definition
class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hidden_dim, n_layers):
        super().__init__()
        self.output_dim = output_dim
        self.rnn = nn.LSTM(emb_dim, hidden_dim, n_layers, batch_first=True)  # RNN layer
        self.fc_out = nn.Linear(hidden_dim, output_dim)  # Output layer

    def forward(self, input):
        output, (hidden, cell) = self.rnn(input)  # Forward pass through RNN
        prediction = self.fc_out(output)  # Predict next token
        return prediction

# Seq2Seq Model Integration
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg):
        trg_len = trg.shape[1]
        hidden = self.encoder(src)  # Initial hidden state from encoder.

        # get top layer hidden states
        last_layer_hidden = hidden[-1] # [batch_size, dim]

        # copy
        dec_input = last_layer_hidden.unsqueeze(1).expand(-1, trg_len, -1)
        # dec_input : [batch_size, target_length, dim]
        output = self.decoder(dec_input)

        return output  # [batch_size, target_length, num_output_label]


### Model Initialization
# Initialize the model components with the specified dimensions and layers
INPUT_DIM = 12  # Number of unique tokens in the input
OUTPUT_DIM = 11  # Number of unique tokens in the output (+1 for padding token)
EMB_DIM = 200
HID_DIM = 200
ENC_LAYERS = 1
DEC_LAYERS = 3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

encoder = Encoder(INPUT_DIM, EMB_DIM, HID_DIM, ENC_LAYERS).to(DEVICE)
decoder = Decoder(OUTPUT_DIM, EMB_DIM, HID_DIM, DEC_LAYERS).to(DEVICE)
model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

# Define the optimizer and loss function
optimizer = optim.AdamW(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()


### Training Loop
def train_model(model, dataloader, optimizer, criterion, epochs):
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        for src, trg in dataloader:
            src, trg = src.to(DEVICE), trg.to(DEVICE)
            optimizer.zero_grad()  #  <-- FOR PYTORCH

            # ---------------------------------------------
            output = model(src, trg)
            # reshape output for loss calculation
            output = output.transpose(1,2)
            loss = criterion(output, trg)
            # ---------------------------------------------

            loss.backward()  #  <-- FOR PYTORCH
            optimizer.step() #  <-- FOR PYTORCH

            epoch_loss += loss.item()
        print(f'Epoch: {epoch+1:02}, Loss: {epoch_loss / len(dataloader):.4f}')
# Training Loop
EPOCHS = 100
train_model(model, addition_dataloader, optimizer, criterion, EPOCHS)
torch.save(model.state_dict(), 'addition_model.pth')


input_char_to_int = addition_dataset.input_char_to_int
output_int_to_char = {idx: char for char, idx in addition_dataset.output_char_to_int.items()}


def test_model(model, input_str, device):
    model.eval()
    with torch.no_grad():
        # Convert input string to numbers
        input_data = [input_char_to_int[char] for char in input_str]
        input_tensor = torch.tensor(input_data, dtype=torch.long).unsqueeze(0).to(device)  # Add batch dimension

        # Model prediction
        dummy_target = torch.zeros((1, 4), dtype=torch.long).to(device)  # Dummy target tensor
        output = model(input_tensor, dummy_target)
        output = output.argmax(dim=2)  # Select the index with the highest probability
        print(output.shape)

        # Convert numeric output back to string
        output_str = ''.join(output_int_to_char[int(idx)] for idx in output[0])
        return output_str
        # return output_str.rstrip('#')  # Remove padding


def do_add(input_str):
    # Prepare input string
    input_str = list(input_str)
    input_str += ['#'] * (7 - len(input_str))  # padding processing

    # Test the model
    output_str = test_model(model, input_str, DEVICE)
    return output_str


input_str = "345+21"
output_str = do_add(input_str)
print(f'Input: {input_str}, Output: {output_str}')

input_str = "223+26"
output_str = do_add(input_str)
print(f'Input: {input_str}, Output: {output_str}')