
# Lab P1 - 02: Construindo o Transformer Encoder "From Scratch"

Este repositório contém a entrega do Laboratório 2 da disciplina de Tópicos em Inteligência Artificial. O objetivo é implementar a passagem direta (Forward Pass) de um bloco Encoder de 6 camadas do modelo Transformer original ("Attention Is All You Need"), operando as matrizes apenas com `numpy` e `pandas`.

## Bibliotecas Utilizadas
- Python 3.x
- numpy
- pandas

## Como rodar o código

1. Clone este repositório no seu ambiente local.
2. É recomendado criar um ambiente virtual para isolar as dependências:
   ```bash
   python -m venv venv
   source venv/bin/activate

    ```

3. Instale os pacotes necessários:
    ```bash
    pip install numpy pandas

    ```


4. Execute o arquivo principal:
    ```bash
    python script.py

    ```



## O que o script faz

Ao rodar o arquivo, o sistema simula um processamento de linguagem natural:

1. Converte a frase de teste em IDs numéricos usando um DataFrame do `pandas`.
2. Cria os embeddings iniciais das palavras.
3. Passa o tensor de entrada tridimensional pelo "Scaled Dot-Product Attention", Conexões Residuais, Layer Normalization e pela Feed-Forward Network por 6 vezes consecutivas (N=6).
4. Imprime no terminal a "Validação de Sanidade", mostrando o shape de entrada, o shape de saída e a matriz densa final (Vetor Z).

## Nota de Crédito

Conforme as regras da disciplina sobre o uso de IA Generativa, registro aqui que utilizei uma IA (Gemini) exclusivamente para tirar dúvidas de sintaxe da biblioteca `numpy` e para o brainstorming das operações matemáticas e regras de broadcasting dos tensores tridimensionais. A estruturação do código, a montagem do loop e a lógica de execução foram feitas por mim, sem o uso de classes prontas geradas por máquina. Mas os comentarios sobre o assunto foram gerados por IA.

