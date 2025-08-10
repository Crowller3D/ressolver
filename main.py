import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from snntorch import functional as SF
from snntorch import spikeplot as spp
import matplotlib.pyplot as plt
import numpy as np
import os

# Importa as funções e classes que definimos
from voice_data import load_voice_data # Assumindo que voice_data.py está na mesma pasta
from snn_model import SNNModel # Assumindo que snn_model.py está na mesma pasta
from train_test_functions import train_one_epoch, evaluate_model # Assumindo que train_test_functions.py está na mesma pasta

# ---

def main():
    # 1. Configurações e Parâmetros
    # Verifique se a GPU está disponível
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    # Parâmetros do Dataset
    # AGORA APONTA PARA O NOVO CSV GERADO PELO audio_processor.py
    CSV_PATH = "../voice_features_with_noise.csv" # Aponta para o CSV gerado pelo audio_processor.py

    NUM_STEPS = 100 # Número de passos de tempo para a codificação de spikes
    SPIKE_NOISE_PROB = 0.05 # Probabilidade de ruído nos spikes

    # Parâmetros do Modelo
    NUM_HIDDEN = 100 # Número de neurônios na camada oculta
    BETA_VALUE = 0.9 # Constante de decaimento para neurônios LIF (entre 0 e 1)

    # Parâmetros de Treinamento
    BATCH_SIZE = 64
    NUM_EPOCHS = 50 # Número de épocas de treinamento
    LEARNING_RATE = 1e-3 # Taxa de aprendizado do otimizador

    # 2. Carregamento e Pré-processamento dos Dados
    print("Carregando e pré-processando os dados...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), input_size, label_encoder = \
        load_voice_data(csv_path=CSV_PATH, num_steps=NUM_STEPS, spike_noise_prob=SPIKE_NOISE_PROB)

    # Cria DataLoaders para iterar sobre os dados em lotes
    # X precisa ser (num_steps, batch_size, input_size) para o modelo SNN,
    # mas o DataLoader espera (batch_size, num_steps, input_size) ou (batch_size, input_size)
    # A função forward do modelo lida com isso.
    # No caso do SNNTorch spikegen.rate, a saída é (num_steps, num_samples, input_size)
    # Precisamos transpor para (num_samples, num_steps, input_size) para o DataLoader
    
    # Ajuste a dimensão do tempo para ser a segunda dimensão para DataLoader
    X_train = X_train.permute(1, 0, 2) # De (num_steps, num_samples, features) para (num_samples, num_steps, features)
    X_val = X_val.permute(1, 0, 2)
    X_test = X_test.permute(1, 0, 2)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(label_encoder.classes_) # Número de classes (2: male, female)
    print(f"Número de classes: {num_classes}")
    print(f"Tamanho de entrada do modelo: {input_size}")

    # 3. Inicialização do Modelo, Otimizador e Função de Perda
    model = SNNModel(num_inputs=input_size, num_hidden=NUM_HIDDEN, num_outputs=num_classes, beta_val=BETA_VALUE)
    model.to(device) # Move o modelo para o dispositivo selecionado

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # CrossEntropyLoss é adequada para classificação multiclasse (binary no caso de 2 classes)
    criterion = nn.CrossEntropyLoss()

    # 4. Treinamento do Modelo
    print("\nIniciando o treinamento...")
    train_losses = []
    val_losses = []
    val_accuracies = []

    best_val_accuracy = 0.0
    best_model_path = "best_snn_model.pth"

    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Época {epoch+1}/{NUM_EPOCHS} ---")
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_accuracy = evaluate_model(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        print(f"Treino Loss: {train_loss:.4f}")
        print(f"Validação Loss: {val_loss:.4f}, Validação Acurácia: {val_accuracy:.4f}")

        # Salva o melhor modelo com base na acurácia de validação
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), best_model_path)
            print(f"Melhor modelo salvo com acurácia de validação: {best_val_accuracy:.4f}")

    print("\nTreinamento concluído!")

    # 5. Carrega o Melhor Modelo e Avalia no Conjunto de Teste
    print(f"\nCarregando o melhor modelo salvo em: {best_model_path}")
    model.load_state_dict(torch.load(best_model_path))
    test_loss, test_accuracy = evaluate_model(model, test_loader, criterion, device)
    print(f"\n--- Resultados no Conjunto de Teste ---")
    print(f"Test Loss: {test_loss:.4f}, Test Acurácia: {test_accuracy:.4f}")

    # 6. Plotar Gráficos de Treinamento
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(range(1, NUM_EPOCHS + 1), train_losses, label='Treino Loss')
    plt.plot(range(1, NUM_EPOCHS + 1), val_losses, label='Validação Loss')
    plt.title('Perda ao Longo das Épocas')
    plt.xlabel('Época')
    plt.ylabel('Perda')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, NUM_EPOCHS + 1), val_accuracies, label='Validação Acurácia', color='orange')
    plt.title('Acurácia de Validação ao Longo das Épocas')
    plt.xlabel('Época')
    plt.ylabel('Acurácia')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

# Garante que main() só seja executada quando o script for rodado diretamente
if __name__ == "__main__":
    main()
