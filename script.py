import numpy as np
import pandas as pd

# =====================================================================
# Passo 1: Preparação dos Dados [cite: 12]
# =====================================================================

# 1. Criando o DataFrame simulando um vocabulário [cite: 15, 16]
vocab = {"o": 0, "banco": 1, "bloqueou": 2, "cartao": 3}
df_vocab = pd.DataFrame(list(vocab.items()), columns=['palavra', 'id'])
print("--- Vocabulário ---")
print(df_vocab.to_string(index=False))
print("\n")

# 2. Frase de entrada convertida em IDs [cite: 17]
frase_ids = [0, 1, 2, 3] 

# 3. Inicializando a Tabela de Embeddings [cite: 18]
d_model = 64 # Simulação com d_model=64 conforme orientação [cite: 19]
vocab_size = len(vocab)
np.random.seed(42) # Semente fixada para reprodutibilidade
embeddings = np.random.randn(vocab_size, d_model) # [cite: 18]

# 4. Tensor de entrada final (X) em formato 3D: (Batch, Seq_Len, d_model) [cite: 20]
X = np.array([[embeddings[idx] for idx in frase_ids]])

# Validação de Sanidade - Entrada 
print(f"Shape inicial de X na Camada 1: {X.shape}")

# =====================================================================
# Passo 2: O Motor Matemático (Funções) 
# =====================================================================

def self_attention(X, W_Q, W_K, W_V, d_k):
    # Gerando Q, K e V [cite: 37]
    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V
    
    # Produto escalar entre Q e a transposta de K em 3D [cite: 38]
    K_T = K.transpose(0, 2, 1) 
    
    # Scaling dividindo por sqrt(d_k) [cite: 39]
    scores = (Q @ K_T) / np.sqrt(d_k)
    
    # Função Softmax própria usando np.exp [cite: 40]
    # (Subtraímos o máximo para estabilidade numérica e evitar divisões por zero ou infinito)
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    softmax_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # Multiplicando pela matriz de valores V [cite: 41]
    return softmax_weights @ V

def layer_norm(x, epsilon=1e-6):
    # Cálculo da média e variância no último eixo [cite: 49]
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    
    # Normalizando o tensor [cite: 57]
    return (x - mean) / np.sqrt(var + epsilon)

def ffn(x, W1, b1, W2, b2):
    # Transformação linear e expansão [cite: 64, 65]
    linear1 = x @ W1 + b1
    
    # Ativação ReLU [cite: 66]
    relu = np.maximum(0, linear1)
    
    # Segunda transformação linear contraindo de volta para d_model [cite: 67]
    return relu @ W2 + b2

# =====================================================================
# Passo 3: Empilhando tudo (N=6 camadas) [cite: 68, 69]
# =====================================================================

N = 6
d_k = 64
d_ff = 256 # Dimensão expandida padrão da FFN

# Pré-inicializando todos os pesos aleatórios para as 6 camadas
pesos = []
for _ in range(N):
    pesos.append({
        'W_Q': np.random.randn(d_model, d_k),  # [cite: 36]
        'W_K': np.random.randn(d_model, d_k),  # [cite: 36]
        'W_V': np.random.randn(d_model, d_k),  # [cite: 36]
        'W1':  np.random.randn(d_model, d_ff), # [cite: 64]
        'b1':  np.zeros(d_ff),
        'W2':  np.random.randn(d_ff, d_model), # [cite: 67]
        'b2':  np.zeros(d_model)
    })

# Loop fazendo o tensor atravessar sequencialmente as camadas [cite: 70]
for i in range(N):
    p = pesos[i]
    
    # Fluxo exato exigido pelo laboratório: [cite: 71]
    # 1. Atenção [cite: 72]
    X_att = self_attention(X, p['W_Q'], p['W_K'], p['W_V'], d_k)
    
    # 2. Add e Normalização 1 [cite: 73]
    X_norm1 = layer_norm(X + X_att)
    
    # 3. Feed Forward [cite: 74]
    X_ffn = ffn(X_norm1, p['W1'], p['b1'], p['W2'], p['b2'])
    
    # 4. Add e Normalização 2 [cite: 75]
    X_out = layer_norm(X_norm1 + X_ffn)
    
    # 5. O output vira o input da próxima [cite: 76]
    X = X_out

# Validação de Sanidade - Saída 
print(f"Shape final de Z após a Camada 6: {X.shape}\n")
print("--- Vetor Z (Representação Contínua Densa) ---")
print(X)