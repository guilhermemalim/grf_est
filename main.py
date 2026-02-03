import pandas as pd
import numpy as np

import torch
from torch.utils.data import DataLoader, random_split
import torch.optim as optim

from src.dataset import FukushiDataset
from src.model import GRF_Reconstructor
from src.trainer import GRFTrainer

import matplotlib.pyplot as plt
from pathlib import Path

def vstack_collate_fn(batch):
    # 'batch' é uma lista de tuplas (data, label)
    X, y = zip(*batch)

    X1 = torch.cat(X, dim=0)
    y1 = torch.cat(y, dim=0)
    
    return X1, y1

if __name__=='__main__':
    base_path = Path('./processed_data/fukushi')
    # dataset = FukushiDataset(base_path=base_path)
    # 1. Preparar Datasets (Train / Val Split)
    # Vamos separar 80% para treino e 20% para validação
    full_dataset = FukushiDataset(
        base_path=base_path,
        window_size=150, window_step=75
    )

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

    # 2. DataLoaders
    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True, collate_fn=vstack_collate_fn)
    val_loader = DataLoader(val_subset, batch_size=64, shuffle=False, collate_fn=vstack_collate_fn)

    # 3. Configuração do Modelo
    input_channels = len(full_dataset.input_cols) # 18
    output_channels = len(full_dataset.target_cols) # 3
    model = GRF_Reconstructor(input_channels=input_channels, output_channels=output_channels, hidden_dim=128, num_layers=2)

    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    # Opcional: Scheduler para reduzir LR se o loss parar de cair
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # 4. INSTANCIAR O TRAINER
    trainer = GRFTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        patience=100,       # Espera 10 épocas ruins antes de desistir
        min_delta=0.0001   # Só considera melhora se o erro cair mais que 0.0001
    )

    # 5. RODAR O TREINAMENTO
    history = trainer.fit(epochs=1000, save_path='meu_modelo_grf.pth')

    # 6. Visualizar Curva de Aprendizado
    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='Treino MSE')
    plt.plot(history['val_loss'], label='Validação MSE')
    plt.title('Curva de Aprendizado: Estimativa de GRF')
    plt.xlabel('Épocas')
    plt.ylabel('Loss (Erro Quadrático Médio)')
    plt.legend()
    plt.grid(True)
    plt.show()

    print('<3')


