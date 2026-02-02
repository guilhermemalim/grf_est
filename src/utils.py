import re
import ezc3d
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.interpolate import interp1d

def find_array_by_dim(d, dim_count):
    """
    Função recursiva que procura o primeiro Array Numpy com 'dim_count' dimensões 
    dentro de um dicionário aninhado.
    """
    if isinstance(d, np.ndarray):
        if d.ndim == dim_count:
            return d
        return None
    
    if isinstance(d, dict):
        for key in d:
            found = find_array_by_dim(d[key], dim_count)
            if found is not None:
                return found
    return None

def find_labels_and_rate(params_dict, group_name):
    """
    Tenta encontrar Labels e Rate dentro do dicionário de parâmetros de forma segura.
    """
    # Normaliza chaves para minúsculo para busca
    p_map = {k.lower(): k for k in params_dict.keys()}
    
    group_key = p_map.get(group_name.lower())
    if not group_key:
        return None, None
    
    group = params_dict[group_key]
    g_map = {k.lower(): k for k in group.keys()}
    
    # Busca Labels
    lbl_key = g_map.get('labels')
    labels = group[lbl_key]['value'] if lbl_key else None
    
    # Busca Rate
    rate_key = g_map.get('rate')
    rate = group[rate_key]['value'][0] if rate_key else None
    
    return labels, rate

def load_fukuchi_ml_ready(file_path, target_freq='markers'):
    print(f"Lendo: {file_path}")
    c = ezc3d.c3d(str(file_path))
    
    # --- 1. Caçando os Marcadores (Array 3D: XYZ x Markers x Frames) ---
    # Navega até 'points' se existir, senão busca no raiz (arriscado, mas tenta)
    data_root = c['data'] if 'data' in c else (c['Data'] if 'Data' in c else c)
    
    # Se existir chave 'points'/'Points', foca a busca lá dentro
    points_subset = data_root
    for k in data_root.keys():
        if k.lower() == 'points':
            points_subset = data_root[k]
            break
            
    # Busca o array 3D dentro do subgrupo
    points = find_array_by_dim(points_subset, 3)
    
    if points is None:
        raise ValueError("Não foi possível encontrar um array 3D (Marcadores) no arquivo.")
    
    # Garante XYZ (remove resíduo se houver 4 dim)
    points = points[:3, :, :] 
    n_frames_m = points.shape[2]

    # --- 2. Caçando a Força (Array 2D: Canais x Frames) ---
    analogs_subset = data_root
    for k in data_root.keys():
        if k.lower() == 'analogs':
            analogs_subset = data_root[k]
            break
            
    analogs = find_array_by_dim(analogs_subset, 2)
    
    if analogs is None:
        # Tenta buscar array de 3 dimensões que possa ser (1 x canais x frames)
        fallback = find_array_by_dim(analogs_subset, 3)
        if fallback is not None:
            analogs = fallback[0, :, :] # Remove dimensão extra
        else:
            raise ValueError("Não foi possível encontrar um array de Força (Analogs) no arquivo.")
    
    # Se o array veio (1, canais, frames) e o 'find' pegou o interno, ajusta
    if analogs.shape[0] == 1 and analogs.ndim == 3:
         analogs = analogs[0, :, :]
         
    n_frames_a = analogs.shape[1]

    # --- 3. Buscando Metadados (Labels e Rate) ---
    params = c['parameters'] if 'parameters' in c else c['Parameters']
    
    labels_m, rate_m = find_labels_and_rate(params, 'POINT')
    labels_a, rate_a = find_labels_and_rate(params, 'ANALOG')
    
    if rate_m is None: rate_m = 150.0 # Fallback comum
    if rate_a is None: rate_a = 300.0 # Fallback comum
    
    # Se não achou labels, cria genéricos
    if labels_m is None: labels_m = [f"M{i}" for i in range(points.shape[1])]
    if labels_a is None: labels_a = [f"A{i}" for i in range(analogs.shape[0])]

    # Limpeza de Labels
    labels_m = [str(l).strip() for l in labels_m]
    labels_a = [str(l).strip() for l in labels_a]

    # --- 4. Montagem dos DataFrames ---
    # Marcadores
    data_m = points.transpose(2, 1, 0).reshape(n_frames_m, -1)
    cols_m = [f"{lbl}_{axis}" for lbl in labels_m for axis in ['X', 'Y', 'Z']]
    df_markers = pd.DataFrame(data_m, columns=cols_m)
    time_m = np.arange(n_frames_m) / rate_m

    # Força
    data_a = analogs.T 
    df_grf = pd.DataFrame(data_a, columns=labels_a)
    time_a = np.arange(n_frames_a) / rate_a

    # --- 5. Sincronização ---
    if target_freq == 'markers':
        # Se os tempos finais forem muito diferentes, avisa, mas interpola
        f_interp = interp1d(time_a, df_grf.values, axis=0, kind='linear', fill_value="extrapolate")
        grf_resampled = f_interp(time_m)
        df_grf_aligned = pd.DataFrame(grf_resampled, columns=df_grf.columns)
        
        df_final = pd.concat([df_markers, df_grf_aligned], axis=1)
        df_final.insert(0, 'Time', time_m)
        
        return df_final
    else:
        return df_markers, df_grf # Retorna separado se quiser debug
    

def standardize_fukuchi_data(df):
    """
    Versão Robusta: Aceita sinônimos para os marcadores (ex: Toe ou Meta).
    """
    
    # --- 1. Força (Mantém igual) ---
    force_cols = [c for c in df.columns if re.match(r'^[Ff].*[XYZ]$', c)]
    fx_cols = [c for c in force_cols if c.endswith('X')]
    fy_cols = [c for c in force_cols if c.endswith('Y')]
    fz_cols = [c for c in force_cols if c.endswith('Z')]
    
    clean_forces = pd.DataFrame()
    clean_forces['GRF_X'] = df[fx_cols].sum(axis=1)
    clean_forces['GRF_Y'] = df[fy_cols].sum(axis=1)
    clean_forces['GRF_Z'] = -df[fz_cols].sum(axis=1)
    
    # --- 2. Marcadores com Sinônimos ---
    # Dicionário: Chave é o nome padrão (Output), Valor é uma lista de tentativas (Input)
    target_map = {
        'L_Pelvis_ASIS': ['L.ASIS', 'L_ASIS', 'L.ASI'],
        'R_Pelvis_ASIS': ['R.ASIS', 'R_ASIS', 'R.ASI'],
        # Tenta achar 'Heel' (Calcanhar)
        'L_Foot_Heel':   ['L.Heel', 'L_Heel', 'L.HEEL'], 
        'R_Foot_Heel':   ['R.Heel', 'R_Heel', 'R.HEEL'],
        # Tenta achar 'Toe' (Ponta), se não achar, tenta 'Meta', 'MT1', 'MTP'
        'L_Foot_Toe':    ['L.Toe', 'L_Toe', 'L.Meta', 'L.MT1', 'L.MT5', 'L_Meta', 'L.MTP'], 
        'R_Foot_Toe':    ['R.Toe', 'R_Toe', 'R.Meta', 'R.MT1', 'R.MT5', 'R_Meta', 'R.MTP'],
        # Joelho e Tornozelo
        # 'L_Knee':        ['L.Knee', 'L_Knee', 'L.KNE'],
        # 'R_Knee':        ['R.Knee', 'R_Knee', 'R.KNE'],
        # 'L_Ankle':       ['L.Ankle', 'L_Ankle', 'L.ANK', 'L.LM', 'L_LM', 'L.Malleolus', 'L.Lat.Mal'],
        # 'R_Ankle':       ['R.Ankle', 'R_Ankle', 'R.ANK', 'R.LM', 'R_LM', 'R.Malleolus', 'R.Lat.Mal']        
    }
    
    clean_markers = pd.DataFrame()
    
    for std_name, aliases in target_map.items():
        found = False
        for alias in aliases:
            # Procura colunas que contenham esse alias
            cols = [c for c in df.columns if alias.lower() in c.lower()]
            
            # Precisa ter X, Y e Z
            if len(cols) >= 3:
                cols.sort()
                # Pega os 3 primeiros (assume X, Y, Z pela ordem alfabética)
                # Ex: L.Heel_X, L.Heel_Y, L.Heel_Z
                xyz = cols[:3]
                
                clean_markers[f"{std_name}_X"] = df[xyz[0]] / 1000.0
                clean_markers[f"{std_name}_Y"] = df[xyz[1]] / 1000.0
                clean_markers[f"{std_name}_Z"] = df[xyz[2]] / 1000.0
                found = True
                break # Achou um sinônimo, para de procurar
        
        if not found:
            print(f"AVISO: Marcador {std_name} não encontrado (Tentou: {aliases}).")
            return None # Descarta arquivo se faltar marcador essencial

    # --- 3. Montagem ---
    df_final = pd.concat([df['Time'], clean_markers, clean_forces], axis=1)
    return df_final

def normalize_markers_for_ml(df):
    df_norm = df.copy()
    
    # --- PASSO 1: Criar o "Centro da Pelve" (Root) ---
    # Tenta achar os marcadores da pelve disponíveis
    # No seu dataset padronizado, usamos nomes como 'L_Pelvis_ASIS_X' ou 'L.ASIS_X'
    # Vamos assumir os nomes que saíram da padronização anterior
    try:
        pelvis_x = (df['L_Pelvis_ASIS_X'] + df['R_Pelvis_ASIS_X']) / 2
        pelvis_y = (df['L_Pelvis_ASIS_Y'] + df['R_Pelvis_ASIS_Y']) / 2
        # Não normalizamos Z da pelve agora para manter a noção de chão
    except KeyError:
        print("Erro: Colunas da Pelve não encontradas para centralização.")
        return df

    # --- PASSO 2: Subtrair Pelve de TODOS os marcadores (Apenas X e Y) ---
    # Identifica todas as colunas de marcadores (que terminam em _X ou _Y)
    marker_cols = [c for c in df.columns if '_X' in c or '_Y' in c or '_Z' in c]
    
    for col in marker_cols:
        if 'GRF' in col: continue # Não mexer na força ainda
        
        if col.endswith('_X'):
            df_norm[col] = df[col] - pelvis_x
        elif col.endswith('_Y'):
            df_norm[col] = df[col] - pelvis_y
        # Z não mexemos (mantemos altura do chão)

    return df_norm

