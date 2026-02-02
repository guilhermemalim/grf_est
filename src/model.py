import torch
import torch.nn as nn
import torch.functional as F
from torch.utils.data import Dataset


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


if __name__ == '__main__':
    # --- Teste de Sanidade ---
    # batch=16, 102 canais de entrada (marcadores), 150 frames de tempo
    modelo = GRF_Reconstructor(input_channels=18, output_channels=3)
    input_tensor = torch.randn(1, 18, 4500) 
    output = modelo(input_tensor)

    print(f"Input Shape: {input_tensor.shape}")
    print(f"Output Shape: {output.shape}") # Deve ser [16, 3, 150]
