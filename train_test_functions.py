import torch
import torch.nn as nn
from tqdm import tqdm # Para barras de progresso
from sklearn.metrics import accuracy_score

# ---

def train_one_epoch(model, dataloader, optimizer, criterion, device):
    """
    Realiza um ciclo de treinamento completo (uma época).

    Args:
        model (torch.nn.Module): O modelo SNN a ser treinado.
        dataloader (torch.utils.data.DataLoader): DataLoader com os dados de treino.
        optimizer (torch.optim.Optimizer): O otimizador.
        criterion (torch.nn.Module): A função de perda (ex: nn.CrossEntropyLoss).
        device (torch.device): O dispositivo para treinamento ('cpu' ou 'cuda').

    Returns:
        float: A perda média da época.
    """
    model.train() # Coloca o modelo em modo de treinamento
    total_loss = 0
    
    # tqdm cria uma barra de progresso para o loop do dataloader
    for data, targets in tqdm(dataloader, desc="Treinando"):
        data = data.to(device)    # Move os dados para o dispositivo
        targets = targets.to(device) # Move os rótulos para o dispositivo

        # --- NOVA LINHA CRÍTICA AQUI ---
        # Transpõe os dados de (batch_size, num_steps, input_size) para (num_steps, batch_size, input_size)
        # para que o modelo SNN possa processá-los corretamente no loop temporal.
        data = data.permute(1, 0, 2) 
        # -------------------------------

        optimizer.zero_grad() # Zera os gradientes acumulados

        # Forward pass: calcula a saída do modelo
        outputs = model(data)

        # Calcula a perda
        loss = criterion(outputs, targets)
        
        # Backward pass: calcula os gradientes
        loss.backward()
        
        # Atualiza os pesos do modelo
        optimizer.step()

        total_loss += loss.item() # Acumula a perda

    return total_loss / len(dataloader) # Retorna a perda média da época

# ---

def evaluate_model(model, dataloader, criterion, device):
    """
    Avalia o modelo em um conjunto de dados (validação ou teste).

    Args:
        model (torch.nn.Module): O modelo SNN a ser avaliado.
        dataloader (torch.utils.data.DataLoader): DataLoader com os dados.
        criterion (torch.nn.Module): A função de perda.
        device (torch.device): O dispositivo para avaliação.

    Returns:
        tuple: (Perda média, Acurácia)
    """
    model.eval() # Coloca o modelo em modo de avaliação (desativa dropout, batchnorm, etc.)
    total_loss = 0
    all_preds = []
    all_targets = []

    with torch.no_grad(): # Desativa o cálculo de gradientes para economizar memória e tempo
        for data, targets in tqdm(dataloader, desc="Avaliando"):
            data = data.to(device)
            targets = targets.to(device)

            # --- NOVA LINHA CRÍTICA AQUI ---
            # Transpõe os dados de (batch_size, num_steps, input_size) para (num_steps, batch_size, input_size)
            # para que o modelo SNN possa processá-los corretamente no loop temporal.
            data = data.permute(1, 0, 2)
            # -------------------------------

            outputs = model(data)
            loss = criterion(outputs, targets)
            total_loss += loss.item()

            # Obtém as previsões (a classe com a maior probabilidade/logit)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy()) # Move para CPU e converte para NumPy
            all_targets.extend(targets.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_targets, all_preds)

    return avg_loss, accuracy
