# KMNIST: treinamento com limite de quarenta épocas

Após a [rodada de dez épocas](../full_seed42/RELATORIO.md), ampliamos o limite de treinamento para 40. As curvas de validação ainda estavam melhorando. Dataset, divisão, seed, ruído, modelos e configuração do otimizador permaneceram iguais.

## Configuração

Mantivemos a parada após duas épocas consecutivas sem melhorar a MSE de validação, sempre recuperando o melhor checkpoint.

O modelo denso parou na época 34, com melhor checkpoint na 32. O convolucional completou 40 épocas e teve sua menor MSE de validação na última, com valor de 0,018346.

## Resultados

| Método | Melhor época | MSE de teste ↓ | PSNR médio (dB) ↑ |
| --- | ---: | ---: | ---: |
| Entrada ruidosa | — | 0.022201 | 16.5491 |
| Denso, limite de 10 | 10 | 0.031112 | 15.5650 |
| Denso, limite de 40 | 32 | 0.027674 | 16.1036 |
| Convolucional, limite de 10 | 10 | 0.025082 | 16.5557 |
| Convolucional, limite de 40 | 40 | 0.021768 | 17.2479 |

Aumentar o treinamento melhorou os dois modelos. A MSE do convolucional caiu aproximadamente 13,2% em relação à primeira rodada e ficou 1,95% abaixo da entrada ruidosa. O PSNR médio aumentou cerca de 0,699 dB em relação à entrada. O denso também melhorou, mas permaneceu pior que essa referência nas duas métricas.

![Reconstruções dos mesmos exemplos do teste](reconstructions.png)

Foram mantidos os mesmos seis exemplos da rodada anterior. O convolucional preserva mais contornos, embora ainda suavize detalhes dos caracteres.

![Curvas de treino e validação](learning_curves.png)

## Discussão

Os resultados indicam que dez épocas eram insuficientes para esta configuração. Mais treinamento trouxe uma melhoria quantitativa ao convolucional, mas o ganho sobre a entrada ruidosa ainda foi pequeno. Como ele continuava melhorando na validação, fizemos uma [rodada com teto de 200 épocas](../earlystop_seed42/RELATORIO.md) para deixar a parada automática encerrar o treino.

O aumento de épocas foi motivado pela validação, mas ocorreu depois de observar os primeiros resultados de teste. Portanto, esta comparação é exploratória. Os checkpoints continuaram sendo escolhidos somente pela validação.

A avaliação usa uma seed por arquitetura e ruído sintético em imagens pequenas. Não foram medidas estabilidade entre execuções ou significância estatística, e a melhoria observada não demonstra recuperação de documentos completos ou de sua legibilidade.

Os índices e os históricos das primeiras dez épocas coincidiram com a rodada anterior. A reavaliação dos pesos em CPU produziu diferenças numéricas pequenas, sem alterar a conclusão.

Configuração: [config.json](config.json). Valores completos: [metrics.json](metrics.json) e [metrics.csv](metrics.csv). Execução: [guia de reprodução](../../experimentos/README.md).
