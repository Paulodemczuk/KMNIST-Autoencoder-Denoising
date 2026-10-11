# KMNIST: treinamento com dez épocas

Esta primeira rodada foi executada em 11/10/2026, com PyTorch 2.14.0+cu130 e uma RTX 5070 de 12 GB. Os parâmetros completos estão em [config.json](config.json).

## Configuração

O treino oficial do KMNIST foi separado em 50.000 imagens de treino e 10.000 de validação, com divisão estratificada e seed 42. As 10.000 imagens oficiais de teste foram mantidas.

Os dois autoencoders receberam imagens com ruído gaussiano de desvio padrão 0,2, limitado ao intervalo [0,1], e foram treinados para reconstruir a imagem limpa. Usamos Adam com learning rate 0,001, batches de 128 e um vetor latente de 64 dimensões. As imagens ruidosas de validação e teste foram as mesmas para ambos os modelos.

O melhor checkpoint de cada modelo foi escolhido pela MSE de validação. Ambos continuaram melhorando até a época dez, quando atingiram o limite desta rodada.

## Resultados

| Método | MSE de teste ↓ | PSNR médio (dB) ↑ | Parâmetros |
| --- | ---: | ---: | ---: |
| Entrada ruidosa | 0.022201 | 16.5491 | 0 |
| Autoencoder denso | 0.031112 | 15.5650 | 435.536 |
| Autoencoder convolucional | 0.025082 | 16.5557 | 211.905 |

O convolucional teve MSE aproximadamente 19,4% menor que a do denso. Entretanto, os dois apresentaram mais erro que a própria entrada ruidosa. O PSNR do convolucional ficou próximo ao da entrada, com diferença de apenas 0,0066 dB. A média do PSNR é calculada por imagem, por isso sua ordenação pode diferir da MSE global.

![Original, entrada ruidosa e reconstruções](reconstructions.png)

O painel mostra o primeiro exemplo de cada uma das seis primeiras classes do teste. As reconstruções têm menos pontos de ruído no fundo, mas também perdem traços finos. Essa perda aparece com mais força no modelo denso.

![Curvas de treino e validação](learning_curves.png)

## Discussão

Nesta configuração, o convolucional reconstruiu melhor que o denso, mas não superou a entrada ruidosa em MSE. A suavização dos caracteres mostra que retirar ruído também pode remover detalhes da imagem original.

Como as curvas de validação ainda estavam caindo na época dez, o próximo experimento ampliou o limite para [quarenta épocas](../epochs40_seed42/RELATORIO.md), mantendo os outros parâmetros. Os resultados desta primeira rodada foram preservados.

Foram usados ruído sintético e uma única seed por modelo. As imagens são caracteres recortados de baixa resolução, e não houve avaliação de OCR ou restauração de documentos completos. Essas condições limitam a generalização dos resultados.

Os valores sem arredondamento estão em [metrics.json](metrics.json), e as instruções de execução estão no [guia de reprodução](../../experimentos/README.md).
