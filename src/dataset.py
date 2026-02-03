import torch
import torch.nn as nn
import torch.functional as F
from torch.utils.data import Dataset

import pickle as pkl
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np

class FukushiDataset(Dataset):
    def __init__(self, 
                 base_path: Path|str, 
                 trials: List[str]|None=None,
                 input_cols: List[str]|None=None,
                 target_cols: List[str]|None=None,
                 window_size: int|None = None,
                 window_step: int|None=None

    ):
        self.base_path = Path(base_path)
        
        self.trials = trials
        if self.trials is None:
            self.trials = [f.stem for f in self.base_path.glob('*')]

        self.input_cols = input_cols
        if self.input_cols is None:
            self.input_cols = [
                'L_Pelvis_ASIS_X', 'L_Pelvis_ASIS_Y', 'L_Pelvis_ASIS_Z',
                'R_Pelvis_ASIS_X', 'R_Pelvis_ASIS_Y', 'R_Pelvis_ASIS_Z',
                'L_Foot_Heel_X', 'L_Foot_Heel_Y', 'L_Foot_Heel_Z', 
                'R_Foot_Heel_X', 'R_Foot_Heel_Y', 'R_Foot_Heel_Z', 
                'L_Foot_Toe_X', 'L_Foot_Toe_Y', 'L_Foot_Toe_Z', 
                'R_Foot_Toe_X', 'R_Foot_Toe_Y', 'R_Foot_Toe_Z'
            ]
            
        self.target_cols = target_cols
        if self.target_cols is None:
            self.target_cols = ['GRF_X', 'GRF_Y', 'GRF_Z']        

        self.window_size = window_size
        self.window_step = window_step
       

    def __len__(self):
        return len(self.trials)
    
    @staticmethod
    def _apply_sliding_window(input_tensor, window_size, window_step):
        unfolded = input_tensor.unfold(-1, window_size, window_step)
        return unfolded.permute(1, 0, 2)

    def __getitem__(self, idx):
        subject_path = self.base_path / f'{self.trials[idx]}.pkl'
        data = pkl.load(open(subject_path, 'rb'))

        # (C, L)
        X = torch.tensor(data[self.input_cols].values.T, dtype=torch.float32)
        y = torch.tensor(data[self.target_cols].values.T, dtype=torch.float32)

        if self.window_size is not None and self.window_step is not None:
            X = self._apply_sliding_window(X, self.window_size, self.window_step)
            y = self._apply_sliding_window(y, self.window_size, self.window_step)

        return X, y


if __name__ == '__main__':
    
    base_path = Path('./processed_data/fukushi')
    dataset = FukushiDataset(base_path=base_path)
    print(dataset)
    dataset[0]

