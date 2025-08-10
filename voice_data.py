# Importa pandas para manipulação de dados tabulares (como Excel)
import pandas as pd
# Importa PyTorch para computação numérica e redes neurais
import torch
# Importa funções para dividir dados em treino/validação/teste
from sklearn.model_selection import train_test_split
# Importa pré-processadores: codificação de rótulos e escalonamento robusto
from sklearn.preprocessing import LabelEncoder, RobustScaler
# Importa gerador de spikes do SNNTorch
from snntorch import spikegen

# A função flip_spikes permanece a mesma, pois é útil para adicionar ruído aos spikes
def flip_spikes(spike_tensor, prob=0.05):
    """Adiciona ruído aos spikes invertendo aleatoriamente alguns deles.
    
    Args:
        spike_tensor: Tensor contendo os spikes (0s e 1s)
        prob: Probabilidade de cada spike ser invertido (0.05 = 5%)
    
    Returns:
        Tensor com spikes modificados aleatoriamente
    """
    # Cria máscara com valores aleatórios seguindo distribuição de Bernoulli
    mask = torch.bernoulli(torch.full_like(spike_tensor, prob))
    # Inverte os spikes onde mask=1 usando aritmética modular
    return (spike_tensor + mask) % 2

def load_voice_data(
    csv_path="voice.csv",  # Caminho do novo arquivo de dados (Gender Recognition by Voice)
    num_steps=100,         # Número de passos temporais para codificação
    spike_noise_prob=0.05  # Probabilidade de adicionar ruído aos spikes
):
    """
    Carrega e pré-processa dados de características vocais para classificação de gênero,
    utilizando o dataset 'Gender Recognition by Voice' do Kaggle.
    
    Processo:
    1. Carrega CSV e codifica rótulos (ex: 'male'→0, 'female'→1).
       (O dataset do Kaggle já tem rótulos 'male'/'female').
    2. Aplica RobustScaler (normalização robusta a outliers).
    3. Divide em conjuntos treino/validação/teste (80%/10%/10%).
    4. Converte para tensores PyTorch.
    5. Codifica em taxa de spikes (rate coding).
    6. Adiciona ruído aos dados de treino/validação.
    
    Retorna:
        (X_train, y_train), (X_val, y_val), (X_test, y_test),
        input_size (int), label_encoder (LabelEncoder)
    """
    # 1. Carrega e prepara os dados
    # O dataset do Kaggle geralmente tem uma coluna chamada 'label' ou 'gender'.
    # Vou assumir 'label' para consistência, mas verifique o CSV baixado.
    df = pd.read_csv(csv_path)

    # O dataset do Kaggle pode ter algumas colunas de ID ou irrelevantes.
    # Certifique-se de que a coluna de rótulos está correta (geralmente 'label' ou 'gender').
    # Vou usar 'label' como padrão. Se o seu CSV tiver 'gender', mude para df["gender"].
    if 'gender' in df.columns:
        df.rename(columns={'gender': 'label'}, inplace=True)
    elif 'label' not in df.columns:
        raise ValueError("A coluna de rótulos ('label' ou 'gender') não foi encontrada no CSV. Verifique o nome da coluna no seu arquivo baixado.")

    le = LabelEncoder()  # Cria codificador de rótulos
    df["label"] = le.fit_transform(df["label"])  # Codifica rótulos como números

    # Separa características (X) e rótulos (y)
    X = df.drop("label", axis=1).values  # Pega todas as colunas exceto 'label'
    y = df["label"].values  # Pega apenas a coluna 'label'

    # 2. Normalização robusta (menos sensível a outliers que StandardScaler)
    scaler = RobustScaler()
    X = scaler.fit_transform(X)  # Ajusta scaler e transforma os dados

    # 3. Divisão estratificada (mantém proporção das classes)
    # Primeira divisão: 80% treino, 20% temporário
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    # Divide o temporário em validação e teste (10% cada)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42
    )

    # 4. Conversão para tensores PyTorch
    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32)  # Características
    to_label = lambda arr: torch.tensor(arr, dtype=torch.long)       # Rótulos

    X_train, y_train = to_tensor(X_train), to_label(y_train)
    X_val, y_val     = to_tensor(X_val),   to_label(y_val)
    X_test, y_test   = to_tensor(X_test),  to_label(y_test)

    # 5. Codificação em spikes (rate coding)
    # Converte valores contínuos em sequências temporais de spikes (0s e 1s)
    X_train = spikegen.rate(X_train, num_steps=num_steps)  # Treino
    X_val   = spikegen.rate(X_val,   num_steps=num_steps)  # Validação
    X_test  = spikegen.rate(X_test,  num_steps=num_steps)  # Teste

    # 6. Adição de ruído (apenas em treino/validação para simular variações reais)
    if spike_noise_prob > 0:
        X_train = flip_spikes(X_train, prob=spike_noise_prob)  # Treino com ruído
        X_val   = flip_spikes(X_val,   prob=spike_noise_prob)  # Validação com ruído

    input_size = X.shape[1]  # Número de características (dimensão de entrada)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), input_size, le