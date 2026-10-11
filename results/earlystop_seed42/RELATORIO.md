# KMNIST: treinamento até a parada automática

Nesta rodada, aumentamos o limite de 40 para 200 épocas, mantendo os demais parâmetros. O objetivo foi deixar a validação determinar o encerramento, em vez de interromper o convolucional enquanto ele ainda melhorava.

## Configuração

A parada ocorre após duas épocas consecutivas sem melhorar a menor MSE de validação. Ao encerrar, o treinamento recupera os pesos da melhor época.

| Modelo | Épocas executadas | Melhor checkpoint |
| --- | ---: | ---: |
| Denso | 34 | 32 |
| Convolucional | 42 | 40 |

No convolucional, a MSE de validação foi 0,0183460 na época 40, 0,0183761 na 41 e 0,0184199 na 42. As duas últimas épocas não melhoraram o checkpoint, acionando a parada automática. Nenhum modelo chegou ao teto de 200 épocas.

## Resultados

| Método | MSE de teste ↓ | PSNR médio (dB) ↑ |
| --- | ---: | ---: |
| Entrada ruidosa | 0.022201 | 16.5491 |
| Autoencoder denso | 0.027674 | 16.1036 |
| Autoencoder convolucional | 0.021768 | 17.2479 |

Os pesos selecionados foram idênticos aos da [rodada com limite de quarenta épocas](../epochs40_seed42/RELATORIO.md). Por isso, as métricas também permaneceram iguais: o convolucional reduziu a MSE da entrada ruidosa em aproximadamente 1,95%, enquanto o denso continuou acima dessa referência.

![Original, entrada ruidosa e reconstruções finais](reconstructions.png)

![Curvas até a parada automática](learning_curves.png)

## Discussão

O teto maior permitiu confirmar o encerramento pela regra de validação, mas não trouxe ganho adicional. Para o convolucional, a melhor época continuou sendo a 40.

A paciência de duas épocas é curta e pode interromper o treino durante oscilações da validação. Ela define uma condição prática de parada, não uma garantia de que nenhuma época futura melhoraria o resultado.

Assim como a rodada de quarenta épocas, esta análise ocorreu após a primeira consulta ao teste e tem caráter exploratório. Também permanecem as limitações de uma única seed por modelo, ruído sintético e imagens pequenas. O ganho observado é modesto e não foi avaliado quanto à significância estatística.

A [configuração](config.json), as [métricas completas](metrics.json), o [CSV](metrics.csv), os pesos e os índices desta rodada estão versionados. Para repetir a execução, seguir o [guia de reprodução](../../experimentos/README.md), usando o arquivo de índices compartilhado e uma nova pasta de saída.
