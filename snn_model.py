import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from snntorch import spikegen

# O gradiente surrogado é uma função de ativação que permite o treinamento
# de redes neurais de picos (SNNs) por retropropagação,
# apesar da natureza não diferenciável dos picos.
# 'fast_sigmoid' é uma escolha comum por sua simplicidade e eficácia.
spike_grad = surrogate.fast_sigmoid()

# ---

class SNNModel(nn.Module):
    """
    Definição de uma Spiking Neural Network (SNN) simples para classificação.

    A arquitetura consiste em:
    - Uma camada linear de entrada.
    - Uma camada de neurônios LIF (Leaky Integrate-and-Fire) para gerar picos.
    - Uma segunda camada linear.
    - Outra camada de neurônios LIF.
    - Uma camada linear final para a saída (logits).
    """
    def __init__(self, num_inputs, num_hidden, num_outputs, beta_val=0.9):
        """
        Inicializa o modelo SNN.

        Args:
            num_inputs (int): Número de características de entrada.
            num_hidden (int): Número de neurônios na camada oculta.
            num_outputs (int): Número de neurônios na camada de saída (classes).
            beta_val (float): Constante de decaimento para os neurônios LIF.
        """
        super().__init__()

        # Inicializa as camadas da rede
        self.fc1 = nn.Linear(num_inputs, num_hidden)
        # Neurônio Leaky Integrate-and-Fire (LIF) da SNNTorch
        # beta_val controla a taxa de decaimento do potencial de membrana
        # spike_grad é a função de gradiente surrogado
        self.lif1 = snn.Leaky(beta=beta_val, spike_grad=spike_grad)

        self.fc2 = nn.Linear(num_hidden, num_outputs)
        self.lif2 = snn.Leaky(beta=beta_val, spike_grad=spike_grad)

    def forward(self, x):
        """
        Define o passo forward do modelo.

        Args:
            x (torch.Tensor): Tensor de entrada (sequência de picos).
                              Formato esperado: (num_steps, batch_size, num_inputs)

        Returns:
            torch.Tensor: Saída média da camada de picos (aproximação dos logits).
        """
        # Inicializa os potenciais de membrana dos neurônios LIF para cada passo no tempo
        mem1 = self.lif1.init_leaky() # Potencial de membrana da primeira camada LIF
        mem2 = self.lif2.init_leaky() # Potencial de membrana da segunda camada LIF

        # Armazena as saídas de picos e potenciais de membrana
        spk2_rec = []
        mem2_rec = []

        # Loop através de cada passo de tempo
        for step in range(x.size(0)):
            # Aplica a primeira camada linear
            cur1 = self.fc1(x[step])
            # Passa a saída pela primeira camada LIF
            spk1, mem1 = self.lif1(cur1, mem1)

            # Aplica a segunda camada linear
            cur2 = self.fc2(spk1) # A entrada da segunda camada são os Picos da primeira
            # Passa a saída pela segunda camada LIF
            spk2, mem2 = self.lif2(cur2, mem2)

            # Armazena os picos e potenciais de membrana da última camada LIF
            spk2_rec.append(spk2)
            mem2_rec.append(mem2)

        # Converte a lista de tensores em um único tensor
        # Retorna a média dos picos (ou potenciais de membrana) da última camada
        # para usar como logits para a função de perda.
        # .stack(dim=0) empilha os tensores ao longo de uma nova dimensão (tempo)
        # .mean(dim=0) calcula a média ao longo da dimensão do tempo
        return torch.stack(spk2_rec, dim=0).mean(dim=0)
        # return torch.stack(mem2_rec, dim=0).mean(dim=0) # Alternativa: usar a média dos potenciais de membrana