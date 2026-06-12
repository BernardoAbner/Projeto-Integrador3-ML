import os
import argparse
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

def load_data(train_path, test_path):
    """
    Carrega os conjuntos de treino e teste processados.
    """
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Arquivo de treino não encontrado em: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Arquivo de teste não encontrado em: {test_path}")
        
    print(f"Carregando dados...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"  - Treino: {train_df.shape[0]} amostras, {train_df.shape[1]} colunas")
    print(f"  - Teste:  {test_df.shape[0]} amostras, {test_df.shape[1]} colunas")
    
    # Separar features (X) e target (y)
    # Assume que a última coluna 'class_encoded' é o target
    target_col = 'class_encoded'
    if target_col not in train_df.columns:
        # Tenta achar por nome alternativo
        cols = train_df.columns.tolist()
        if 'class' in cols:
            train_df.drop(columns=['class'], inplace=True, errors='ignore')
            test_df.drop(columns=['class'], inplace=True, errors='ignore')
        target_col = cols[-1]
        
    X_train = train_df.drop(columns=[target_col], errors='ignore')
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col], errors='ignore')
    y_test = test_df[target_col]
    
    return X_train, y_train, X_test, y_test

def run_cross_validation(model, X, y, model_name, sample_weight=None):
    """
    Executa validação cruzada estratificada de 5 folds.
    """
    print(f"\n--- Validação Cruzada (Stratified 5-Fold) - {model_name} ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Métricas a avaliar
    scoring = ['accuracy', 'f1_macro', 'f1_weighted']
    
    # Se houver sample_weight para o XGBoost, passamos na chamada do fit
    fit_params = {}
    if sample_weight is not None:
        fit_params = {'sample_weight': sample_weight}
        
    cv_results = cross_validate(
        model, X, y, cv=cv, scoring=scoring, 
        params=fit_params, return_train_score=False, n_jobs=-1
    )
    
    mean_acc = cv_results['test_accuracy'].mean()
    std_acc = cv_results['test_accuracy'].std()
    mean_f1_macro = cv_results['test_f1_macro'].mean()
    mean_f1_weighted = cv_results['test_f1_weighted'].mean()
    
    print(f"  Acurácia:     {mean_acc:.4f} (+/- {std_acc:.4f})")
    print(f"  F1-Score Macro:    {mean_f1_macro:.4f}")
    print(f"  F1-Score Weighted: {mean_f1_weighted:.4f}")
    
    return {
        'CV_Accuracy': mean_acc,
        'CV_F1_Macro': mean_f1_macro,
        'CV_F1_Weighted': mean_f1_weighted
    }

def plot_confusion_matrix(y_true, y_pred, classes, title, filepath):
    """
    Gera e salva o gráfico da matriz de confusão.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalizar por linha (valores reais)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_norm, annot=cm, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes,
        cbar=True, square=True, annot_kws={"size": 11}
    )
    plt.ylabel('Classe Real', fontsize=12)
    plt.xlabel('Classe Predita', fontsize=12)
    plt.title(title, fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"  Matriz de confusão salva em: {filepath}")

def plot_feature_importance(model, feature_names, title, filepath):
    """
    Gera e salva o gráfico de importância de features.
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Limitar às top 15 features se houver muitas
        top_n = min(15, len(feature_names))
        
        plt.figure(figsize=(10, 6))
        sns.barplot(
            x=importances[indices[:top_n]],
            y=[feature_names[i] for i in indices[:top_n]],
            palette="viridis"
        )
        plt.title(title, fontsize=14, pad=15)
        plt.xlabel('Importância Relativa', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300)
        plt.close()
        print(f"  Gráfico de importância de features salvo em: {filepath}")
    else:
        print("  Este modelo não possui atributo feature_importances_.")

def plot_multiclass_roc(model, X_test, y_test, classes, title, filepath):
    """
    Gera e salva a curva ROC multiclasse.
    """
    n_classes = len(classes)
    y_test_bin = label_binarize(y_test, classes=range(n_classes))
    
    # Obter probabilidades de predição
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
    else:
        print("  Modelo não suporta predict_proba. Pulando ROC.")
        return

    # Se for classificação binária (n_classes = 2), a saída de proba e binarização difere
    # No nosso caso são 8 classes, então prosseguimos normal
    
    plt.figure(figsize=(10, 8))
    
    # Plotar uma curva para cada classe
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{classes[i]} (AUC = {roc_auc:.4f})')
        
    plt.plot([0, 1], [0, 1], 'k--', lw=1.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taxa de Falsos Positivos (FPR)', fontsize=12)
    plt.ylabel('Taxa de Verdadeiros Positivos (TPR)', fontsize=12)
    plt.title(title, fontsize=14, pad=15)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"  Curva ROC salva em: {filepath}")

def train_and_evaluate(model, X_train, y_train, X_test, y_test, classes, feature_names, model_name, output_dir, sample_weight=None):
    """
    Treina o modelo no conjunto completo de treino, avalia no teste e gera relatórios e gráficos.
    """
    print(f"\n--- Treinando Modelo Completo: {model_name} ---")
    
    # Ajuste de pesos
    if sample_weight is not None:
        model.fit(X_train, y_train, sample_weight=sample_weight)
    else:
        model.fit(X_train, y_train)
        
    # Predições
    y_pred = model.predict(X_test)
    
    # Métricas
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"Resultados no Teste - {model_name}:")
    print(f"  Acurácia:          {acc:.4f}")
    print(f"  F1-Score Macro:    {f1_macro:.4f}")
    print(f"  F1-Score Weighted: {f1_weighted:.4f}")
    
    print("\nRelatório de Classificação:")
    report = classification_report(y_test, y_pred, target_names=classes, zero_division=0)
    print(report)
    
    # Salvar Relatório de Classificação em TXT
    reports_path = os.path.join(output_dir, 'reports')
    os.makedirs(reports_path, exist_ok=True)
    with open(os.path.join(reports_path, f'report_{model_name.lower().replace(" ", "_")}.txt'), 'w', encoding='utf-8') as f:
        f.write(f"=== RELATÓRIO DE CLASSIFICAÇÃO - {model_name} ===\n\n")
        f.write(report)
        f.write(f"\nOutras Métricas:\n")
        f.write(f"Acurácia: {acc:.6f}\n")
        f.write(f"Precision (Macro): {prec_macro:.6f}\n")
        f.write(f"Recall (Macro): {rec_macro:.6f}\n")
        f.write(f"F1-Score (Macro): {f1_macro:.6f}\n")
        f.write(f"F1-Score (Weighted): {f1_weighted:.6f}\n")
        
    # Gráficos
    figures_dir = os.path.join(output_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    
    # 1. Matriz de Confusão
    plot_confusion_matrix(
        y_test, y_pred, classes,
        title=f'Matriz de Confusão (Normalizada) - {model_name}',
        filepath=os.path.join(figures_dir, f'matriz_confusao_{model_name.lower().replace(" ", "_")}.png')
    )
    
    # 2. Importância de Features
    plot_feature_importance(
        model, feature_names,
        title=f'Importância das Features - {model_name}',
        filepath=os.path.join(figures_dir, f'feature_importance_{model_name.lower().replace(" ", "_")}.png')
    )
    
    # 3. Curva ROC
    plot_multiclass_roc(
        model, X_test, y_test, classes,
        title=f'Curva ROC Multiclasse - {model_name}',
        filepath=os.path.join(figures_dir, f'curva_roc_{model_name.lower().replace(" ", "_")}.png')
    )
    
    return {
        'Accuracy': acc,
        'Precision_Macro': prec_macro,
        'Recall_Macro': rec_macro,
        'F1_Macro': f1_macro,
        'F1_Weighted': f1_weighted
    }

def main(train_path, test_path, encoder_path, output_dir, run_mode):
    """
    Ponto de entrada do script para treinar, validar, comparar e salvar os modelos.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Carregar transformador de classes para obter os nomes legíveis
    if not os.path.exists(encoder_path):
        raise FileNotFoundError(f"Label Encoder não encontrado em: {encoder_path}")
    with open(encoder_path, 'rb') as f:
        le = pickle.load(f)
    classes = le.classes_.tolist()
    
    # 2. Carregar dados
    X_train, y_train, X_test, y_test = load_data(train_path, test_path)
    feature_names = X_train.columns.tolist()
    
    # Calcular pesos de classe para treino do XGBoost
    # XGBoost precisa de pesos por exemplo (sample weights)
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
    
    results = {}
    models_to_save = {}
    
    # 3. Random Forest
    if run_mode in ['rf', 'both']:
        rf_model = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)
        
        # Validação cruzada
        cv_res = run_cross_validation(rf_model, X_train, y_train, "Random Forest")
        
        # Treino e Teste completo
        test_res = train_and_evaluate(
            rf_model, X_train, y_train, X_test, y_test, 
            classes, feature_names, "Random Forest", output_dir
        )
        
        results['Random Forest'] = {**cv_res, **test_res}
        models_to_save['model_rf.pkl'] = rf_model
        
    # 4. XGBoost
    if run_mode in ['xgb', 'both']:
        # XGBClassifier infere automaticamente multiclasse se houver mais de 2 classes
        xgb_model = XGBClassifier(
            random_state=42, 
            eval_metric='mlogloss',
            objective='multi:softprob',
            n_jobs=-1
        )
        
        # Validação cruzada
        cv_res = run_cross_validation(xgb_model, X_train, y_train, "XGBoost", sample_weight=sample_weights)
        
        # Treino e Teste completo
        test_res = train_and_evaluate(
            xgb_model, X_train, y_train, X_test, y_test, 
            classes, feature_names, "XGBoost", output_dir, sample_weight=sample_weights
        )
        
        results['XGBoost'] = {**cv_res, **test_res}
        models_to_save['model_xgb.pkl'] = xgb_model
        
    # 5. Salvar Modelos Serializados
    for filename, model_obj in models_to_save.items():
        save_path = os.path.join(output_dir, filename)
        with open(save_path, 'wb') as f:
            pickle.dump(model_obj, f)
        print(f"  Modelo {filename} salvo em: {save_path}")
        
    # 6. Comparação dos Modelos
    if len(results) > 1:
        print("\n=== COMPARAÇÃO FINAL DOS MODELOS ===")
        comparison_df = pd.DataFrame(results).T
        print(comparison_df.to_string())
        
        # Salvar tabela de comparação
        csv_path = os.path.join(output_dir, 'comparacao_modelos.csv')
        comparison_df.to_csv(csv_path)
        print(f"\nTabela de comparação salva em: {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treinamento e Avaliação de Modelos SNMP")
    parser.add_argument("--train_path", type=str, default="projeto-rede-industrial/projeto-rede-industrial/data/processed/train.csv",
                        help="Caminho para train.csv")
    parser.add_argument("--test_path", type=str, default="projeto-rede-industrial/projeto-rede-industrial/data/processed/test.csv",
                        help="Caminho para test.csv")
    parser.add_argument("--encoder_path", type=str, default="projeto-rede-industrial/projeto-rede-industrial/outputs/label_encoder.pkl",
                        help="Caminho para o label_encoder.pkl")
    parser.add_argument("--output_dir", type=str, default="projeto-rede-industrial/projeto-rede-industrial/outputs/",
                        help="Diretório onde os modelos e gráficos serão salvos")
    parser.add_argument("--run_mode", type=str, default="both", choices=['rf', 'xgb', 'both'],
                        help="Quais modelos executar (rf, xgb, both)")
    
    args = parser.parse_args()
    
    main(args.train_path, args.test_path, args.encoder_path, args.output_dir, args.run_mode)
