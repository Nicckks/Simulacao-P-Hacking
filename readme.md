# 📊 Simulação de P‑Hacking em Testes Estatísticos

Este repositório contém um script em **Python** que demonstra, de forma prática, como manipulações aparentemente “inocentes” na análise de dados podem alterar drasticamente o **p‑valor** de um teste estatístico — um fenômeno conhecido como **p‑hacking**.

A simulação mostra como a exclusão seletiva de outliers pode levar a conclusões enganosas sobre significância estatística.

## 🧪 Objetivo

O código:

1. Gera dois conjuntos de **dados simulados** (grupo controle e grupo teste).
2. Realiza um **teste t de Student** para comparar as médias.
3. Aplica diferentes **limiares de exclusão** de valores extremos para simular p‑hacking.
4. Mostra como o **p‑valor** muda conforme os dados são manipulados.
5. Gera um gráfico ilustrando o impacto dessas manipulações.

## 📁 Estrutura do Código

### 1. Simulação dos Dados

Grupo controle: média **50**, desvio padrão **10**
Grupo teste: média **52**, desvio padrão **10**
Tamanho de cada grupo: **100** observações
Distribuição: **normal**

```python
controle = np.random.normal(loc=50, scale=10, size=n)
teste = np.random.normal(loc=52, scale=10, size=n)
```

### 2. Teste t Original

**O teste t** é aplicado sem manipulação dos dados:

```python
stats.ttest_ind(...)
```
Esse **p‑valor** representa a análise “honesta”.

### 3. Simulação de P‑Hacking

O código aplica diferentes limiares de exclusão de outliers:

- Limiar varia de **0 a 2.5** (25 valores)
- Para cada limiar, valores fora de um intervalo ajustado são removidos
- Um novo **teste t** é calculado

Isso simula práticas como:

- Remover **outliers** sem justificativa
- Ajustar filtros até “dar significância”
- Repetir testes múltiplos sem correção

### 4. Visualização

O script gera um gráfico:

    Eixo X: limiar de exclusão
    Eixo Y: p‑valor resultante

    Linha vermelha: nível de significância 0.05

Esse gráfico evidencia como manipulações podem “forçar” significância estatística.

## 📉 Resultados Esperados

O **p‑valor** original tende a ficar próximo de **0.014**, indicando diferença real entre os grupos.

Com manipulações, alguns **p‑valores** podem cair para valores extremamente baixos (ex.: 7.15e‑08).

Isso demonstra como o **p‑hacking** pode distorcer a interpretação dos dados.

## ⚠️ Discussão Ética

O que é **P‑Hacking**?

Uso indevido de técnicas estatísticas para obter **p‑valor < 0.05**, incluindo:

- Exclusão seletiva de dados
- Múltiplos testes sem correção
- Ajuste de parâmetros até “funcionar”

Por que é um problema?

- Engana a comunidade científica
- Prejudica políticas públicas e decisões clínicas
- Viola códigos de ética (FAPESP, CNPq, CONFE)
- Compromete a reprodutibilidade

## 📚 Reflexões Filosóficas

**Kant:** p‑hacking não pode ser universalizado → é antiético.
**Aristóteles:** falta de prudência (phronesis).
**Mill:** causa mais danos do que benefícios → antiutilitarista.

## ✅ Boas Práticas para Evitar P‑Hacking

- Registrar previamente o plano de análise (preregistration)
- Aplicar correções para múltiplos testes
- Reportar todas as análises realizadas
- Disponibilizar dados e código
- Consultar estatísticos quando necessário

## 🛠️ Dependências

- **Python 3.8+**
- **NumPy**
- **Pandas**
- **SciPy**
- **Matplotlib**
- **Seaborn**

## 📦 Instalação:

```bash
pip install numpy pandas scipy matplotlib seaborn
```

## ▶️ Como Executar
```bash
python simulacao_p_hacking.py
```

O gráfico será exibido automaticamente.