import torch
import numpy as np
import copy
from tqdm import tqdm # Barra de progresso (pip install tqdm)

import torch
import numpy as np
import copy
import sys
from tqdm import tqdm

class GRFTrainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, 
                 device=None, scheduler=None, patience=7, min_delta=1e-4):
        """
        Trainer com Early Stopping integrado.
        
        Args:
            patience (int): Número de épocas para esperar melhora antes de parar.
            min_delta (float): Melhora mínima no Loss para resetar o contador.
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        
        # Configurações de Early Stopping
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0  # Conta épocas "ruins" consecutivas
        self.early_stop = False
        
        # Histórico e Melhor Modelo
        self.history = {'train_loss': [], 'val_loss': [], 'val_rmse': []}
        self.best_val_loss = float('inf')
        self.best_model_wts = copy.deepcopy(model.state_dict())

    def _train_step(self):
        self.model.train()
        running_loss = 0.0
        pbar = tqdm(self.train_loader, desc="Treinando", leave=False)
        
        for x_batch, y_batch in pbar:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # Forward & Backward
            preds = self.model(x_batch)
            loss = self.criterion(preds, y_batch)
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            running_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
        return running_loss / len(self.train_loader)

    def _val_step(self):
        self.model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in self.val_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                preds = self.model(x_batch)
                loss = self.criterion(preds, y_batch)
                running_loss += loss.item()
        
        avg_loss = running_loss / len(self.val_loader)
        rmse = np.sqrt(avg_loss)
        return avg_loss, rmse

    def fit(self, epochs, save_path='best_grf_model.pth'):
        print(f"Iniciando treinamento em: {self.device}")
        print(f"Early Stopping Ativado: Paciência={self.patience}, Min Delta={self.min_delta}")
        
        for epoch in range(epochs):
            # Passos de Treino e Validação
            train_loss = self._train_step()
            val_loss, val_rmse = self._val_step()
            
            # Scheduler
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Atualizar Histórico
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_rmse'].append(val_rmse)
            
            # --- LÓGICA DE EARLY STOPPING ---
            # Verifica se o Loss melhorou mais que o min_delta
            if val_loss < (self.best_val_loss - self.min_delta):
                self.best_val_loss = val_loss
                self.best_model_wts = copy.deepcopy(self.model.state_dict())
                torch.save(self.model.state_dict(), save_path)
                
                self.counter = 0  # Resetar contagem
                status = f"-> Melhoria! Modelo Salvo. (Loss: {val_loss:.5f})"
            else:
                self.counter += 1
                status = f"-> Sem melhoria. ({self.counter}/{self.patience})"
            
            # Log da Época
            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Train Loss: {train_loss:.5f} | "
                  f"Val Loss: {val_loss:.5f} | "
                  f"{status}")
            
            # Checar condição de parada
            if self.counter >= self.patience:
                print(f"\nEARLY STOPPING ACIONADO NA ÉPOCA {epoch+1}.")
                print("O modelo parou de aprender na validação.")
                break
        
        print("\nTreinamento Concluído.")
        # Carregar o melhor modelo encontrado antes de parar
        self.model.load_state_dict(self.best_model_wts)
        return self.history    
