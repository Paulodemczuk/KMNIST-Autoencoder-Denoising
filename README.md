# KMNIST Autoencoder Denoising

Comparação entre autoencoders denso e convolucional para remoção de ruído em caracteres japoneses históricos, usando PyTorch. Trabalho da disciplina Inteligência Artificial II.

O dataset é **Kuzushiji-MNIST (KMNIST)**, composto por caracteres cursivos de hiragana. A tarefa é reconstruir a imagem limpa a partir de uma versão com ruído, não identificar o caractere.

## Resultados

Execução em RTX 5070 de 12 GB e PyTorch 2.14.0+cu130:

| Método | MSE de teste ↓ | PSNR médio (dB) ↑ |
| --- | ---: | ---: |
| Entrada ruidosa | 0.022201 | 16.5491 |
| Autoencoder denso | 0.027674 | 16.1036 |
| Autoencoder convolucional | 0.021768 | 17.2479 |

O convolucional reduziu a MSE da entrada ruidosa em aproximadamente **1,95%**. O denso permaneceu acima dessa referência. O ganho foi pequeno, e as reconstruções ainda apresentam perda de detalhes.

![Exemplos fixos do teste](results/earlystop_seed42/reconstructions.png)

![Curvas de aprendizado](results/earlystop_seed42/learning_curves.png)

[Relatório final](results/earlystop_seed42/RELATORIO.md), [métricas CSV](results/earlystop_seed42/metrics.csv), [configuração](results/earlystop_seed42/config.json) e [curvas](results/earlystop_seed42/learning_curves.png).

As rodadas de [dez épocas](results/full_seed42/RELATORIO.md) e [quarenta épocas](results/epochs40_seed42/RELATORIO.md) estão preservadas. O aumento do limite foi motivado pela validação, mas ocorreu após a primeira consulta ao teste; as rodadas posteriores têm caráter exploratório. Foi usada uma seed por arquitetura, sem avaliação de significância estatística. Os resultados se restringem a ruído sintético em caracteres recortados, sem avaliação de OCR ou documentos completos.

## Experimento

- KMNIST: imagens 28 × 28, em escala de cinza, com dez classes balanceadas.
- Divisão: **50.000 treino / 10.000 validação / 10.000 teste**. A validação foi separada do treino oficial; o teste oficial foi preservado.
- Os [índices da divisão](results/earlystop_seed42/split_indices.pt) estão versionados. `--splits` carrega os mesmos exemplos na mesma ordem; sem essa opção, o programa gera a divisão com a seed informada.
- Pixels em [0,1], ruído gaussiano de desvio padrão 0,2 e clipping. Validação e teste usam ruído fixo, compartilhado pelos modelos; o treino recebe novas realizações.
- Denso: 784 → 256 → 64 → 256 → 784; 435.536 parâmetros.
- Convolucional: encoder com stride 2 e canais 16/32, vetor latente de 64 dimensões e decoder com convoluções transpostas; 211.905 parâmetros.
- Adam com learning rate 0,001, batch 128 e seed 42. Os checkpoints são escolhidos pela menor MSE de validação.
- Parada após duas épocas consecutivas sem melhora, com teto de 200. O denso parou na 34, com melhor checkpoint na 32; o convolucional parou na 42, com melhor checkpoint na 40.

Mesmo com os índices fixos, hardware e versões diferentes podem alterar os resultados numéricos e a época de parada.

## Execução rápida

Recomendado: Python **3.13**. No Windows / PowerShell, execute os comandos na raiz do repositório:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experimentos/test_experiment.py
.\.venv\Scripts\python.exe experimentos/experiment.py --smoke --epochs 1 --device cpu --splits results/earlystop_seed42/split_indices.pt --output results/meu_smoke
```

Esse teste curto verifica o pipeline em CPU. Para usar GPU NVIDIA, siga a instalação CUDA do [guia de execução](experimentos/README.md) antes do treinamento completo:

```powershell
.\.venv\Scripts\python.exe experimentos/experiment.py --device auto --epochs 200 --seed 42 --splits results/earlystop_seed42/split_indices.pt --output results/minha_reproducao
```

O programa baixa os dados automaticamente. A pasta de saída deve ser nova ou vazia. `auto` usa CUDA quando disponível e CPU nos demais casos.

O guia também contém comandos para Linux/macOS e a descrição dos arquivos gerados. Os testes locais foram feitos com um ambiente PyTorch já instalado; uma instalação do zero ainda não foi validada.

## Arquivos

`experimentos/` contém o script, testes e instruções. `results/` reúne configurações, métricas, históricos, relatórios e figuras das três rodadas.

Os pesos finais [dense.pt](results/earlystop_seed42/dense.pt) e [conv.pt](results/earlystop_seed42/conv.pt) estão incluídos. O [guia](experimentos/README.md#avaliar-os-pesos-salvos) mostra como carregá-los. Dados e ambiente virtual não são versionados.

As execuções registradas usaram o código preservado no commit `c31cf24`, cujo SHA-256 corresponde ao registrado em `config.json`. A versão atual acrescenta o carregamento e a validação dos índices, sem mudar modelos ou hiperparâmetros.

## Fontes e licença

- [Dataset e código dos autores](https://github.com/rois-codh/kmnist).
- [Clanuwat et al., Deep Learning for Classical Japanese Literature, 2018](https://arxiv.org/abs/1812.01718).
- [Torchvision KMNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.KMNIST.html).

**Dados e figuras:** “KMNIST Dataset”, criado por CODH, adaptado do “Kuzushiji Dataset”, criado por NIJL e outros, DOI 10.20676/00000341. Os dados e suas adaptações seguem [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Nos painéis, as imagens foram modificadas pela adição de ruído e pelos modelos.

Essa licença se refere aos dados e às figuras derivadas. O código deste repositório está licenciado sob a licença [MIT](LICENSE).
