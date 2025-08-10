# Importações necessárias
import pandas as pd
import torch
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
from sklearn.metrics import classification_report
from snntorch import spikegen
import logging
from pathlib import Path
from typing import Tuple, Optional, Union
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OverfittingDetector:
    """Detector de problemas que causam acurácia artificialmente alta."""
    
    @staticmethod
    def detect_data_leakage(df: pd.DataFrame, label_col: str) -> dict:
        """Detecta vazamento de dados que pode causar overfitting."""
        issues = {}
        
        # 1. Verifica duplicatas exatas
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            issues['exact_duplicates'] = duplicates
            logger.warning(f"⚠️  {duplicates} amostras duplicadas encontradas!")
        
        # 2. Verifica near-duplicates (características muito similares)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_df = df[numeric_cols].drop(columns=[label_col] if label_col in numeric_cols else [])
        
        # Calcula correlações entre amostras (computacionalmente caro, usar amostra)
        if len(df) > 1000:
            sample_df = df.sample(1000, random_state=42)
            numeric_sample = sample_df[numeric_cols].drop(columns=[label_col] if label_col in numeric_cols else [])
        else:
            numeric_sample = numeric_df
            
        # Detecta amostras muito similares
        corr_matrix = np.corrcoef(numeric_sample.values)
        high_corr_pairs = np.where((corr_matrix > 0.99) & (corr_matrix < 1.0))
        near_duplicates = len(high_corr_pairs[0])
        
        if near_duplicates > 0:
            issues['near_duplicates'] = near_duplicates
            logger.warning(f"⚠️  {near_duplicates} pares de amostras muito similares (>99% correlação)")
        
        # 3. Verifica se há colunas com vazamento temporal ou de informação futura
        suspicious_cols = []
        for col in df.columns:
            if any(keyword in col.lower() for keyword in ['id', 'index', 'time', 'date', 'future', 'target']):
                if col != label_col:
                    suspicious_cols.append(col)
        
        if suspicious_cols:
            issues['suspicious_columns'] = suspicious_cols
            logger.warning(f"⚠️  Colunas suspeitas de vazamento: {suspicious_cols}")
        
        return issues
    
    @staticmethod
    def analyze_class_separation(X: np.ndarray, y: np.ndarray) -> dict:
        """Analisa se as classes são muito facilmente separáveis."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import cross_val_score
        
        # Teste com modelo simples
        clf = LogisticRegression(random_state=42, max_iter=1000)
        cv_scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy')
        
        analysis = {
            'mean_cv_accuracy': cv_scores.mean(),
            'std_cv_accuracy': cv_scores.std(),
            'min_cv_accuracy': cv_scores.min(),
            'max_cv_accuracy': cv_scores.max()
        }
        
        if cv_scores.mean() > 0.95:
            logger.warning(f"⚠️  Classes muito facilmente separáveis! CV accuracy: {cv_scores.mean():.3f}")
            logger.warning("    Isso pode indicar vazamento de dados ou problema no dataset")
        
        return analysis

class RobustVoiceDataProcessor:
    """
    Processador robusto que detecta e previne overfitting em dados vocais.
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        self.data_stats = {}
        self.overfitting_detector = OverfittingDetector()
        
    def aggressive_noise_injection(self, spike_tensor: torch.Tensor, noise_types: dict) -> torch.Tensor:
        """
        Injeta múltiplos tipos de ruído para prevenir overfitting.
        
        Args:
            spike_tensor: Tensor de spikes
            noise_types: Dicionário com tipos e intensidades de ruído
        """
        generator = torch.Generator().manual_seed(self.random_state)
        noisy_tensor = spike_tensor.clone()
        
        # 1. Flip noise (ruído de inversão)
        if 'flip_prob' in noise_types and noise_types['flip_prob'] > 0:
            flip_mask = torch.bernoulli(
                torch.full_like(spike_tensor, noise_types['flip_prob']), 
                generator=generator
            )
            noisy_tensor = (noisy_tensor + flip_mask) % 2
        
        # 2. Dropout noise (zerar spikes aleatoriamente)
        if 'dropout_prob' in noise_types and noise_types['dropout_prob'] > 0:
            dropout_mask = torch.bernoulli(
                torch.full_like(spike_tensor, 1 - noise_types['dropout_prob']), 
                generator=generator
            )
            noisy_tensor = noisy_tensor * dropout_mask
        
        # 3. Burst noise (rajadas de spikes aleatórios)
        if 'burst_prob' in noise_types and noise_types['burst_prob'] > 0:
            burst_mask = torch.bernoulli(
                torch.full_like(spike_tensor, noise_types['burst_prob']), 
                generator=generator
            )
            noisy_tensor = torch.clamp(noisy_tensor + burst_mask, 0, 1)
        
        # 4. Temporal jitter (embaralhar alguns passos temporais)
        if 'temporal_jitter' in noise_types and noise_types['temporal_jitter'] > 0:
            jitter_prob = noise_types['temporal_jitter']
            # Para cada amostra, embaralhar alguns time steps
            for i in range(noisy_tensor.shape[1]):  # Para cada amostra
                if torch.rand(1, generator=generator) < jitter_prob:
                    # Embaralhar ordem temporal para algumas características
                    n_features_to_jitter = int(noisy_tensor.shape[2] * 0.1)  # 10% das características
                    features_idx = torch.randperm(noisy_tensor.shape[2], generator=generator)[:n_features_to_jitter]
                    
                    for feat_idx in features_idx:
                        time_perm = torch.randperm(noisy_tensor.shape[0], generator=generator)
                        noisy_tensor[:, i, feat_idx] = noisy_tensor[time_perm, i, feat_idx]
        
        return noisy_tensor
    
    def create_harder_splits(self, X: np.ndarray, y: np.ndarray, 
                           test_size: float = 0.2) -> Tuple[np.ndarray, ...]:
        """
        Cria divisões mais desafiadoras para prevenir overfitting.
        
        Estratégias:
        1. Divisão temporal simulada (se aplicável)
        2. Divisão por grupos de características similares
        3. Validação cruzada estratificada mais rigorosa
        """
        
        # Estratégia 1: Divisão baseada em características extremas
        # Coloca amostras com valores mais extremos no conjunto de teste
        extreme_indices = []
        for feature_idx in range(X.shape[1]):
            feature_values = X[:, feature_idx]
            # Pega 5% dos valores mais extremos (muito altos ou muito baixos)
            n_extreme = int(len(feature_values) * 0.05)
            extreme_high = np.argsort(feature_values)[-n_extreme:]
            extreme_low = np.argsort(feature_values)[:n_extreme]
            extreme_indices.extend(extreme_high)
            extreme_indices.extend(extreme_low)
        
        extreme_indices = list(set(extreme_indices))
        
        # Se temos muitas amostras extremas, usar algumas para teste
        if len(extreme_indices) > len(X) * test_size * 0.5:
            n_extreme_test = int(len(X) * test_size * 0.3)
            extreme_test_indices = np.random.choice(extreme_indices, n_extreme_test, replace=False)
            
            # Resto da divisão normal
            remaining_indices = [i for i in range(len(X)) if i not in extreme_test_indices]
            X_remaining, y_remaining = X[remaining_indices], y[remaining_indices]
            
            remaining_test_size = (len(X) * test_size - len(extreme_test_indices)) / len(remaining_indices)
            
            X_train, X_test_normal, y_train, y_test_normal = train_test_split(
                X_remaining, y_remaining, 
                test_size=remaining_test_size, 
                stratify=y_remaining,
                random_state=self.random_state
            )
            
            # Combinar testes
            X_test = np.vstack([X[extreme_test_indices], X_test_normal])
            y_test = np.hstack([y[extreme_test_indices], y_test_normal])
            
            logger.info(f"Divisão com {len(extreme_test_indices)} amostras extremas no teste")
            
        else:
            # Divisão normal se não temos amostras extremas suficientes
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=self.random_state
            )
        
        return X_train, X_test, y_train, y_test
    
    def load_and_process(
        self,
        csv_path: Union[str, Path],
        num_steps: int = 100,
        aggressive_augmentation: bool = True,
        noise_config: Optional[dict] = None,
        remove_suspicious_features: bool = True,
        use_harder_splits: bool = True,
        feature_subsample_ratio: float = 1.0,
        detect_leakage: bool = True
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
        """
        Processa dados com foco na prevenção de overfitting.
        
        Args:
            csv_path: Caminho do arquivo CSV
            num_steps: Passos temporais para spikes
            aggressive_augmentation: Se usar augmentação agressiva
            noise_config: Configuração de ruídos
            remove_suspicious_features: Remove características suspeitas
            use_harder_splits: Usa divisões mais desafiadoras
            feature_subsample_ratio: Proporção de características a usar (para simular dados limitados)
            detect_leakage: Se deve detectar vazamento de dados
        """
        
        if noise_config is None:
            noise_config = {
                'flip_prob': 0.1,      # Mais agressivo
                'dropout_prob': 0.05,   # Dropout de spikes
                'burst_prob': 0.03,     # Rajadas aleatórias
                'temporal_jitter': 0.1  # Jitter temporal
            }
        
        logger.info("🔍 Iniciando processamento com detecção de overfitting...")
        
        # 1. Carregamento
        df = pd.read_csv(csv_path)
        logger.info(f"Dataset carregado: {df.shape}")
        
        # 2. Detecção de vazamento de dados
        if detect_leakage:
            label_col = self._detect_label_column(df)
            leakage_issues = self.overfitting_detector.detect_data_leakage(df, label_col)
            
            if leakage_issues:
                logger.error("🚨 PROBLEMAS DETECTADOS NO DATASET:")
                for issue, details in leakage_issues.items():
                    logger.error(f"   - {issue}: {details}")
                
                # Tratamento automático de alguns problemas
                if 'exact_duplicates' in leakage_issues:
                    df = df.drop_duplicates()
                    logger.info(f"✅ Duplicatas removidas. Novo tamanho: {df.shape}")
                
                if 'suspicious_columns' in leakage_issues and remove_suspicious_features:
                    cols_to_remove = leakage_issues['suspicious_columns']
                    df = df.drop(columns=cols_to_remove)
                    logger.info(f"✅ Colunas suspeitas removidas: {cols_to_remove}")
        
        # 3. Processamento padrão
        label_col = self._detect_label_column(df)
        
        # Codificação de rótulos
        self.label_encoder = LabelEncoder()
        df[label_col] = self.label_encoder.fit_transform(df[label_col])
        
        # Separação X, y
        X = df.drop(label_col, axis=1).values
        y = df[label_col].values
        
        # 4. Análise de separabilidade das classes
        separation_analysis = self.overfitting_detector.analyze_class_separation(X, y)
        self.data_stats['class_separation'] = separation_analysis
        
        # 5. Subsample de características (para simular datasets mais difíceis)
        if feature_subsample_ratio < 1.0:
            n_features_keep = int(X.shape[1] * feature_subsample_ratio)
            feature_indices = np.random.choice(X.shape[1], n_features_keep, replace=False)
            X = X[:, feature_indices]
            logger.info(f"🎯 Usando {n_features_keep}/{df.shape[1]-1} características")
        
        # 6. Normalização
        self.scaler = RobustScaler()
        X = self.scaler.fit_transform(X)
        
        # 7. Divisão dos dados (normal ou mais difícil)
        if use_harder_splits:
            logger.info("🎯 Usando divisões mais desafiadoras...")
            X_train, X_test, y_train, y_test = self.create_harder_splits(X, y)
            # Validação da divisão de treino
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.125, stratify=y_train, random_state=self.random_state
            )
        else:
            X_train, X_tmp, y_train, y_tmp = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=self.random_state
            )
            X_val, X_test, y_val, y_test = train_test_split(
                X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=self.random_state
            )
        
        logger.info(f"Divisão final: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        
        # 8. Conversão para tensores
        X_train = torch.tensor(X_train, dtype=torch.float32)
        X_val = torch.tensor(X_val, dtype=torch.float32)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.long)
        y_val = torch.tensor(y_val, dtype=torch.long)
        y_test = torch.tensor(y_test, dtype=torch.long)
        
        # 9. Codificação de spikes
        X_train = spikegen.rate(X_train, num_steps=num_steps)
        X_val = spikegen.rate(X_val, num_steps=num_steps)
        X_test = spikegen.rate(X_test, num_steps=num_steps)
        
        # 10. Augmentação agressiva (apenas treino)
        if aggressive_augmentation:
            logger.info("🎯 Aplicando augmentação agressiva no conjunto de treino...")
            X_train = self.aggressive_noise_injection(X_train, noise_config)
            
            # Augmentação moderada na validação
            val_noise = {k: v * 0.3 for k, v in noise_config.items()}  # 30% da intensidade
            X_val = self.aggressive_noise_injection(X_val, val_noise)
        
        # 11. Estatísticas finais
        self.data_stats.update({
            'final_shapes': {
                'train': X_train.shape,
                'val': X_val.shape, 
                'test': X_test.shape
            },
            'noise_config': noise_config if aggressive_augmentation else None
        })
        
        logger.info("✅ Processamento concluído com foco anti-overfitting!")
        
        return ((X_train, y_train), (X_val, y_val), (X_test, y_test), 
                X.shape[1], self.label_encoder)
    
    def _detect_label_column(self, df: pd.DataFrame) -> str:
        """Detecta coluna de rótulos."""
        possible_labels = ['label', 'gender', 'class', 'target', 'y']
        for col in possible_labels:
            if col in df.columns:
                return col
        return df.columns[-1]
    
    def create_diagnostic_report(self) -> str:
        """Cria relatório diagnóstico sobre possível overfitting."""
        report = "\n" + "="*50
        report += "\n🔍 RELATÓRIO DIAGNÓSTICO DE OVERFITTING"
        report += "\n" + "="*50
        
        if 'class_separation' in self.data_stats:
            sep = self.data_stats['class_separation']
            report += f"\n\n📊 ANÁLISE DE SEPARABILIDADE:"
            report += f"\n   • Acurácia média (CV): {sep['mean_cv_accuracy']:.3f}"
            report += f"\n   • Desvio padrão: {sep['std_cv_accuracy']:.3f}"
            report += f"\n   • Faixa: {sep['min_cv_accuracy']:.3f} - {sep['max_cv_accuracy']:.3f}"
            
            if sep['mean_cv_accuracy'] > 0.98:
                report += "\n   ⚠️  ALERTA: Classes extremamente separáveis!"
                report += "\n       Possível vazamento de dados ou problema no dataset."
            elif sep['mean_cv_accuracy'] > 0.95:
                report += "\n   ⚠️  CUIDADO: Classes muito fáceis de separar."
                report += "\n       Modelo pode estar sobreajustando facilmente."
        
        if 'noise_config' in self.data_stats and self.data_stats['noise_config']:
            report += f"\n\n🎯 AUGMENTAÇÃO APLICADA:"
            for noise_type, intensity in self.data_stats['noise_config'].items():
                report += f"\n   • {noise_type}: {intensity}"
        
        report += f"\n\n📈 RECOMENDAÇÕES PARA TREINO:"
        report += f"\n   • Use regularização forte (dropout >= 0.3)"
        report += f"\n   • Monitore train vs val loss constantemente"
        report += f"\n   • Use early stopping agressivo"
        report += f"\n   • Considere cross-validation k-fold"
        report += f"\n   • Teste com diferentes arquiteturas (mais simples)"
        
        return report

# Função de conveniência atualizada
def load_voice_data_robust(csv_path="voice.csv", num_steps=100, 
                          prevent_overfitting=True, **kwargs):
    """
    Versão robusta do carregador com prevenção de overfitting.
    """
    processor = RobustVoiceDataProcessor()
    
    if prevent_overfitting:
        # Configuração anti-overfitting
        result = processor.load_and_process(
            csv_path=csv_path,
            num_steps=num_steps,
            aggressive_augmentation=True,
            use_harder_splits=True,
            feature_subsample_ratio=0.8,  # Usa apenas 80% das características
            **kwargs
        )
    else:
        # Configuração padrão
        result = processor.load_and_process(
            csv_path=csv_path,
            num_steps=num_steps,
            aggressive_augmentation=False,
            **kwargs
        )
    
    # Imprime diagnóstico
    print(processor.create_diagnostic_report())
    
    return result

# Exemplo de uso
if __name__ == "__main__":
    # Teste com prevenção agressiva de overfitting
    try:
        data = load_voice_data_robust(
            csv_path="voice.csv",
            num_steps=50,  # Menos steps para mais dificuldade
            prevent_overfitting=True
        )
        
        (X_train, y_train), (X_val, y_val), (X_test, y_test), input_size, le = data
        
        print(f"\n✅ Dados processados com prevenção de overfitting:")
        print(f"   • Train: {X_train.shape}")
        print(f"   • Val: {X_val.shape}") 
        print(f"   • Test: {X_test.shape}")
        print(f"   • Classes: {le.classes_}")
        
    except FileNotFoundError:
        print("❌ Arquivo voice.csv não encontrado")
        print("   Baixe de: https://www.kaggle.com/primaryobjects/voicegender")