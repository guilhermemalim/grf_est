import torch
import torch.nn as nn
import torch.functional as F
from torch.utils.data import Dataset
import math

class GRF_Reconstructor(nn.Module):
    def __init__(self, input_channels, output_channels, hidden_dim=128, num_layers=2, dropout=0.2):
        """
        Args:
            input_channels (int): Número de marcadores * 3 (ex: 34*3 = 102)
            hidden_dim (int): Tamanho do vetor latente da LSTM
            num_layers (int): Quantidade de camadas empilhadas
        """
        super(GRF_Reconstructor, self).__init__()
        
        # Bi-Directional LSTM
        # batch_first=True espera [Batch, Length, Features]
        self.lstm = nn.LSTM(
            input_size=input_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Camada de Saída (Head)
        # Recebe hidden_dim * 2 (por ser bidirecional) e cospe output_channels
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, output_channels) # Saída: GRF_X, GRF_Y, GRF_Z
        )

    def forward(self, x):
        # x shape de entrada: [Batch, Channels, Length] (ex: [32, 102, 150])
        
        # 1. Permutar para formato PyTorch LSTM: [Batch, Length, Channels]
        x = x.permute(0, 2, 1) 
        
        # 2. Processamento Recorrente
        # out shape: [Batch, Length, Hidden*2]
        lstm_out, _ = self.lstm(x)
        
        # 3. Regressão (mapeia features latentes para força 3D)
        # predictions shape: [Batch, Length, 3]
        predictions = self.regressor(lstm_out)
        
        # 4. Retornar ao formato original: [Batch, 3, Length]
        return predictions.permute(0, 2, 1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Cria matriz de posições (Pe)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Registra como buffer (não é parâmetro treinável)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x: [Batch, Length, Channels]
        # Adiciona encoding posicional aos embeddings
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class BiomechanicsTransformer(nn.Module):
    def __init__(self, input_dim, d_model=128, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.1):
        """
        Transformer Encoder para Regressão de Série Temporal (GRF).
        """
        super().__init__()
        
        # 1. Input Projection (Marcadores -> Espaço Latente)
        # Transforma 18 ou 34 canais em d_model (ex: 128)
        self.input_linear = nn.Linear(input_dim, d_model)
        
        # 2. Positional Encoding (Crucial para Transformers saberem a ordem temporal)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        # 3. Transformer Encoder Layers
        # batch_first=True é vital para manter [Batch, Length, Features]
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 4. Output Head (Latente -> 3 Forças)
        self.decoder = nn.Linear(d_model, 3)

    def forward(self, x):
        # x input: [Batch, Channels, Length] (Vindo do seu DataLoader atual)
        
        # Transformers no PyTorch esperam [Batch, Length, Features]
        # Então precisamos permutar a entrada
        x = x.permute(0, 2, 1) # -> [Batch, Length, Channels]
        
        # Projeção Linear + Positional Encoding
        x = self.input_linear(x)
        x = self.pos_encoder(x)
        
        # Passa pelo Transformer
        # mask=None porque queremos que todos vejam todos (atenção completa)
        x = self.transformer_encoder(x)
        
        # Regressão Final
        x = self.decoder(x) # -> [Batch, Length, 3]
        
        # Volta para o formato esperado pelo Loss [Batch, 3, Length]
        return x.permute(0, 2, 1)


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.2):
        """
        Bloco Residual com Convolução Dilatada 1D.
        Mantém a dimensão temporal (Length) inalterada.
        """
        super().__init__()
        
        # Cálculo de Padding para manter 'same' size com dilatação
        # Fórmula: P = (Kernel - 1) * Dilation / 2
        padding = (kernel_size - 1) * dilation // 2
        
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, 
                               padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, 
                               padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += residual # Skip Connection (O "Res" da ResNet)
        out = self.relu(out)
        
        return out

class ResNetGRF(nn.Module):
    def __init__(self, input_channels, output_channels=3, hidden_dim=64, num_blocks=5, kernel_size=3):
        """
        ResNet-1D para regressão biomecânica.
        
        Args:
            input_channels: 18 (6 marcadores * 3 eixos)
            output_channels: 3 (GRF X, Y, Z)
            hidden_dim: Largura da rede (64 ou 128)
            num_blocks: Profundidade. Com num_blocks=5 e dilation exponencial, 
                        o campo de visão cobre >100 frames facilmente.
        """
        super().__init__()
        
        # 1. Entrada: Projeção de Features (Mistura Sinergias Espaciais)
        # Kernel=1 aqui atua como uma "Dense Layer" aplicada frame a frame
        self.start_conv = nn.Conv1d(input_channels, hidden_dim, kernel_size=1)
        self.bn_start = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        
        # 2. Backbone: Extração de Dinâmica Temporal
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            # Dilatação cresce: 1, 2, 4, 8, 16...
            # Isso captura desde o tremor rápido até o movimento lento da passada
            dilation = 2 ** i 
            self.blocks.append(ResidualBlock(
                hidden_dim, 
                kernel_size=kernel_size, 
                dilation=dilation
            ))
            
        # 3. Saída: Regressão Final
        self.end_conv = nn.Conv1d(hidden_dim, output_channels, kernel_size=1)

    def forward(self, x):
        # x Input: [Batch, Channels, Length] (Vindo do DataLoader 3D)
        
        x = self.start_conv(x)
        x = self.bn_start(x)
        x = self.relu(x)
        
        for block in self.blocks:
            x = block(x)
            
        x = self.end_conv(x)
        
        # Output: [Batch, 3, Length]
        return x

if __name__ == '__main__':
    # --- Teste de Sanidade ---
    # batch=16, 102 canais de entrada (marcadores), 150 frames de tempo
    modelo = GRF_Reconstructor(input_channels=18, output_channels=3)
    input_tensor = torch.randn(1, 18, 4500) 
    output = modelo(input_tensor)

    print(f"Input Shape: {input_tensor.shape}")
    print(f"Output Shape: {output.shape}") # Deve ser [16, 3, 150]
