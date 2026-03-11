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

