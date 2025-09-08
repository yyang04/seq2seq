import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x


class Seq2SeqSTransformer(nn.Module):
    def __init__(self, ntoken, d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, device, dropout=0.1):
        super(Seq2SeqSTransformer, self).__init__()
        self.d_model = d_model
        self.device = device
        self.embedding = nn.Embedding(ntoken, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        self.transformer = nn.Transformer(d_model=d_model,
                                          nhead=nhead,
                                          num_encoder_layers=num_encoder_layers,
                                          num_decoder_layers=num_decoder_layers,
                                          dim_feedforward=dim_feedforward,
                                          dropout=dropout,
                                          batch_first=True)

        self.fc_out = nn.Linear(d_model, ntoken)

    def forward(self, src, tgt, pad_token_id=0):
        src_key_padding_mask = (src == pad_token_id)
        tgt_key_padding_mask = (tgt == pad_token_id)

        src = self.embedding(src) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        tgt = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt = self.pos_encoder(tgt)

        tgt_seq_length = tgt.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_seq_length).to(tgt.device).bool()

        tgt_mask = tgt_mask.bool()
        src_key_padding_mask = src_key_padding_mask.bool()
        tgt_key_padding_mask = tgt_key_padding_mask.bool()

        output = self.transformer(src, # [batch_size, seq_len, d_model]
                                  tgt, # [batch_size, seq_len, d_model]
                                  tgt_mask=tgt_mask,  # [seq_len, seq_len]
                                  src_key_padding_mask=src_key_padding_mask,
                                  tgt_key_padding_mask=tgt_key_padding_mask,
                                  memory_key_padding_mask=src_key_padding_mask)

        output = self.fc_out(output)
        output = output.transpose(1, 2)  # [batch_size, out_dim, trg_len]
        return output

    def predict(self, src, max_len=20, sos_token=1, eos_token=2, pad_token=0):

        src = torch.tensor(src, dtype=torch.long).unsqueeze(0).to(self.device)  # [1, src_len]

        self.eval()
        with torch.no_grad():
            src_mask = (src == pad_token)
            src_emb = self.embedding(src) * math.sqrt(self.d_model)
            src_emb = self.pos_encoder(src_emb)

            # 初始化目标序列为SOS token
            tgt = torch.ones(1, 1, dtype=torch.long).fill_(sos_token).to(self.device)  # [1, 1]
            output_sequence = []

            for i in range(max_len):
                # 准备目标序列的嵌入和位置编码
                tgt_emb = self.embedding(tgt) * math.sqrt(self.d_model)
                tgt_emb = self.pos_encoder(tgt_emb)

                # 生成目标掩码
                tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(self.device)

                # 通过Transformer
                output = self.transformer(src_emb,
                                          tgt_emb,
                                          tgt_mask=tgt_mask,
                                          src_key_padding_mask=src_mask,
                                          memory_key_padding_mask=src_mask)

                # 获取最后一个token的预测
                output = self.fc_out(output)  # [1, seq_len, ntoken]
                next_token_logits = output[:, -1, :]  # 只取最后一个时间步 [1, ntoken]
                next_token = torch.argmax(next_token_logits, dim=-1).item()
                output_sequence.append(next_token)
                if next_token == eos_token:
                    break
                tgt = torch.cat([tgt, torch.ones(1, 1, dtype=torch.long).fill_(next_token).to(self.device)], dim=1)

            return output_sequence
