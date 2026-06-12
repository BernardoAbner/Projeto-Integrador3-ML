import os
import glob
import argparse
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def load_data(data_dir):
    """
    Carrega todos os arquivos CSV contidos no diretório especificado.
    """
    search_path = os.path.join(data_dir, "*.csv")
    csv_files = glob.glob(search_path)
    
    if not csv_files:
        raise FileNotFoundError(f"Nenhum arquivo CSV encontrado em: {data_dir}")
        
    print(f"Encontrados {len(csv_files)} arquivos CSV. Carregando e concatenando...")
    df_list = []
    for f in csv_files:
        temp_df = pd.read_csv(f)
        print(f"  - {os.path.basename(f)}: {temp_df.shape[0]} linhas, {temp_df.shape[1]} colunas")
        df_list.append(temp_df)
        
    df = pd.concat(df_list, ignore_index=True)
    print(f"Dataset consolidado: {df.shape[0]} linhas, {df.shape[1]} colunas")
    return df

def clean_data(df):
    """
    Trata valores nulos (imputação pela mediana) e remove duplicatas baseando-se nas features numéricas.
    """
    df_clean = df.copy()
    
    # Valores nulos
    nulos = df_clean.isnull().sum().sum()
    if nulos > 0:
        print(f"Tratando {nulos} valores ausentes com imputação por mediana...")
        df_clean.fillna(df_clean.median(numeric_only=True), inplace=True)
    else:
        print("Nenhum valor ausente encontrado.")
        
    # Duplicatas baseadas apenas nas colunas numéricas
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    duplicatas = df_clean.duplicated(subset=numeric_cols).sum()
    if duplicatas > 0:
        print(f"Removendo {duplicatas} linhas duplicadas...")
        df_clean.drop_duplicates(subset=numeric_cols, inplace=True)
        df_clean.reset_index(drop=True, inplace=True)
        print(f"Dataset limpo: {df_clean.shape[0]} linhas")
    else:
        print("Nenhuma duplicata encontrada.")
        
    return df_clean

def remove_low_variance(df, numeric_cols):
    """
    Remove colunas numéricas com variância igual a zero.
    """
    df_filtered = df.copy()
    variances = df_filtered[numeric_cols].var()
    zero_var_cols = variances[variances == 0].index.tolist()
    
    if zero_var_cols:
        print(f"Removendo {len(zero_var_cols)} features com variância zero: {zero_var_cols}")
        df_filtered.drop(columns=zero_var_cols, inplace=True)
    else:
        print("Nenhuma feature com variância zero detectada.")
        
    return df_filtered

def remove_high_correlation(df, numeric_cols, threshold=0.95):
    """
    Remove colunas redundantes com correlação linear absoluta superior ao limite estabelecido.
    """
    df_filtered = df.copy()
    corr_matrix = df_filtered[numeric_cols].corr().abs()
    
    # Matriz triangular superior
    upper = corr_matrix.where(np.triu(np.ones_like(corr_matrix, dtype=bool), k=1))
    
    to_drop = set()
    for col in upper.columns:
        correlated = upper.index[upper[col] > threshold].tolist()
        if correlated:
            # Drop da coluna atual que tem correlação forte com alguma anterior
            to_drop.add(col)
            
    if to_drop:
        print(f"Removendo {len(to_drop)} features redundantes (correlação > {threshold}): {list(to_drop)}")
        df_filtered.drop(columns=list(to_drop), inplace=True)
    else:
        print(f"Nenhum par com correlação superior a {threshold} detectado.")
        
    return df_filtered

def run_preprocessing(data_dir, output_dir, scaler_path, encoder_path):
    """
    Função principal que orquestra todo o pipeline de pré-processamento.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Carregar
    df = load_data(data_dir)
    
    # 2. Limpar
    df_clean = clean_data(df)
    
    # Listar features numéricas
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    
    # 3. Remover variância zero
    df_clean = remove_low_variance(df_clean, numeric_cols)
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    
    # 4. Remover multicolinearidade
    df_clean = remove_high_correlation(df_clean, numeric_cols, threshold=0.95)
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    
    # 5. Label Encoding no Target
    if 'class' not in df_clean.columns:
        raise KeyError("Coluna alvo 'class' não encontrada no dataset.")
        
    le = LabelEncoder()
    df_clean['class_encoded'] = le.fit_transform(df_clean['class'])
    
    print("\nMapeamento de Classes:")
    for code, label in enumerate(le.classes_):
        count = (df_clean['class_encoded'] == code).sum()
        print(f"  {code} -> {label} ({count} amostras, {count/len(df_clean)*100:.2f}%)")
        
    # 6. Normalização (StandardScaler)
    scaler = StandardScaler()
    df_scaled = df_clean.copy()
    df_scaled[numeric_cols] = scaler.fit_transform(df_clean[numeric_cols])
    
    # 7. Split Treino/Teste (80/20, estratificado)
    X = df_scaled[numeric_cols]
    y = df_scaled['class_encoded']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    print(f"\nTreino/Teste split realizado:")
    print(f"  Treino: {X_train.shape[0]} amostras")
    print(f"  Teste: {X_test.shape[0]} amostras")
    
    # 8. Salvar Datasets
    # snmp_cleaned.csv: Limpo, sem redundâncias, com encoding do target, mas sem normalização
    df_clean.to_csv(os.path.join(output_dir, 'snmp_cleaned.csv'), index=False)
    
    # snmp_scaled.csv: Limpo, sem redundâncias, com encoding do target e com normalização
    df_scaled_full = df_scaled[numeric_cols + ['class', 'class_encoded']]
    df_scaled_full.to_csv(os.path.join(output_dir, 'snmp_scaled.csv'), index=False)
    
    # Splits de treino/teste
    train_data = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
    test_data = pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)
    
    train_data.to_csv(os.path.join(output_dir, 'train.csv'), index=False)
    test_data.to_csv(os.path.join(output_dir, 'test.csv'), index=False)
    
    # 9. Salvar objetos de transformação
    os.makedirs(os.path.dirname(os.path.abspath(scaler_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(encoder_path)), exist_ok=True)
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    with open(encoder_path, 'wb') as f:
        pickle.dump(le, f)
    
    print(f"\n[SUCESSO] Todos os arquivos processados e artefatos salvos com sucesso em: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de Pré-processamento SNMP")
    parser.add_argument("--data_dir", type=str, default="projeto-rede-industrial/projeto-rede-industrial/data/raw/snmp_dataset/",
                        help="Diretório contendo os arquivos CSV brutos")
    parser.add_argument("--output_dir", type=str, default="projeto-rede-industrial/projeto-rede-industrial/data/processed/",
                        help="Diretório onde os arquivos processados serão salvos")
    parser.add_argument("--scaler_path", type=str, default="projeto-rede-industrial/projeto-rede-industrial/outputs/standard_scaler.pkl",
                        help="Caminho onde salvar o standard_scaler.pkl")
    parser.add_argument("--encoder_path", type=str, default="projeto-rede-industrial/projeto-rede-industrial/outputs/label_encoder.pkl",
                        help="Caminho onde salvar o label_encoder.pkl")
    
    args = parser.parse_args()
    
    run_preprocessing(args.data_dir, args.output_dir, args.scaler_path, args.encoder_path)
