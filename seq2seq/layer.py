import torch.nn as nn
import torch
import math

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, n_layers):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hidden_dim, n_layers, batch_first=True)

    def forward(self, src):
        # src: [batch_size, src_len]
        embedded = self.embedding(src)
        output, (hidden, cell) = self.rnn(embedded)
        return hidden, cell # [n_layers, batch_size, hid_dim]


class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hidden_dim, n_layers):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hidden_dim, n_layers, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, input, hidden, cell):
        # input [batch_size, trg_len]
        # hidden, cell [n_layers, batch_size, hid_dim]
        # output [batch_size, trg_len, out_dim]
        hidden, cell = hidden.contiguous(), cell.contiguous()
        embedded = self.embedding(input)
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        prediction = self.fc_out(output)
        return prediction, hidden, cell # [batch_size, trg_len, out_dim]


class Seq2SeqModel(nn.Module):
    def __init__(self, input_dim, output_dim, emb_dim, hidden_dim, enc_layers, dec_layers, device):
        super().__init__()
        self.dec_layers = dec_layers
        self.encoder = Encoder(input_dim, emb_dim, hidden_dim, enc_layers)
        self.decoder = Decoder(output_dim, emb_dim, hidden_dim, dec_layers)
        self.device = device

    def forward(self, src, trg):
        # src [batch_size, src_len]
        # trg [batch_size, trg_len]
        hidden, cell = self.encoder(src)  # [n_layers, batch_size, hid_dim]
        layer_hidden = hidden[-1].unsqueeze(0).repeat(self.dec_layers, 1, 1).contiguous() # [n_layers, batch_size, hid_dim]
        layer_cell = cell[-1].unsqueeze(0).repeat(self.dec_layers, 1, 1).contiguous()
        output, _, _ = self.decoder(trg, layer_hidden, layer_cell)
        output = output.transpose(1,2) # [batch_size, out_dim, trg_len]
        return output

    def predict(self, src, max_len=5, sos_token=1, eos_token=2):
        # src List[src_len]
        src = torch.tensor(src, dtype=torch.long).unsqueeze(0).to(self.device)
        self.eval()
        with torch.no_grad():
            hidden, cell = self.encoder(src)
            hidden = hidden[-1].unsqueeze(0).repeat(self.dec_layers, 1, 1).contiguous()
            cell = cell[-1].unsqueeze(0).repeat(self.dec_layers, 1, 1).contiguous()

            input = torch.tensor([[sos_token]]).to(self.device)
            output_sequence = []

            for t in range(max_len):
                output, hidden, cell = self.decoder(input, hidden, cell)
                top1 = output.argmax(2)[:, -1].item()
                output_sequence.append(top1)
                if top1 == eos_token:
                    break
                input = torch.tensor([[top1]]).to(self.device)
            return output_sequence

