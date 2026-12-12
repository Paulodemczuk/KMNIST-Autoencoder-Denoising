# Executar os experimentos

O script `experiment.py` treina dois autoencoders em PyTorch para remoção de ruído no KMNIST. Todas as instruções abaixo partem da **raiz do repositório**, não da pasta `experimentos/`.

## Ambiente

Use Python **3.13** e as versões de [requirements.txt](../requirements.txt).

### Windows / PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experimentos/test_experiment.py
```

Para GPU NVIDIA, instale as wheels CUDA 13.0 antes do treino. Elas exigem uma GPU e um driver compatíveis; o CUDA Toolkit separado não é necessário para essa instalação.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Se o hardware não for compatível, use CPU ou consulte o [seletor oficial do PyTorch](https://pytorch.org/get-started/locally/) para outra instalação. Uma versão diferente deve ser registrada ao comparar resultados.

### Linux / macOS

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python experimentos/test_experiment.py
```

No Linux com GPU NVIDIA, o comando CUDA é o mesmo, substituindo o executável por `.venv/bin/python`. No macOS, o script usa CPU; MPS não está implementado.

Os testes foram executados em Windows, com um ambiente PyTorch existente. A instalação do zero e a execução em outros sistemas ainda não foram verificadas.

## Treinamento

Nos exemplos seguintes, substitua `python` pelo executável do ambiente virtual: `.\.venv\Scripts\python.exe` no Windows ou `.venv/bin/python` no Linux/macOS.

Para conferir o pipeline em CPU:

```bash
python experimentos/experiment.py --smoke --epochs 1 --device cpu --splits results/earlystop_seed42/split_indices.pt --output results/meu_smoke
```

O smoke usa 1.000 imagens de treino, 200 de validação e 200 de teste. Seus resultados não entram na comparação principal.

Para repetir o treinamento com parada automática:

```bash
python experimentos/experiment.py --device auto --epochs 200 --seed 42 --splits results/earlystop_seed42/split_indices.pt --output results/minha_reproducao
```

A execução completa usa 50.000 treino / 10.000 validação / 10.000 teste. `--epochs 200` define apenas o teto: o treino encerra após duas épocas consecutivas sem melhorar a MSE de validação e restaura o melhor checkpoint. Nas execuções registradas, o denso parou na 34, com melhor época na 32; o convolucional parou na 42, com melhor época na 40.

Para repetir os limites das rodadas anteriores:

```bash
python experimentos/experiment.py --epochs 10 --splits results/earlystop_seed42/split_indices.pt --output results/minha_rodada10
python experimentos/experiment.py --epochs 40 --splits results/earlystop_seed42/split_indices.pt --output results/minha_rodada40
```

### Opções importantes

- `--device auto`: usa CUDA quando disponível, caso contrário CPU. `cpu` força CPU; `cuda` exige uma instalação CUDA funcional.
- `--splits`: carrega os índices completos salvos, sem refazer o sorteio. O arquivo é validado para impedir sobreposição, índices repetidos ou fora de faixa e conjuntos incompletos.
- `--seed 42`: mantém as sementes de inicialização e ruído. Os índices fixos não garantem resultados numéricos idênticos entre hardwares ou versões.
- `--output`: deve apontar para uma pasta nova ou vazia. Para executar novamente, escolha outro nome.
- `--data`: altera a pasta de cache. Por padrão, os dados são baixados por HTTPS para `data/` e reutilizados nas próximas execuções.

A opção `--smoke` pode ser combinada com os índices completos compartilhados. Um arquivo de índices gerado pelo próprio smoke não é aceito como divisão completa.

## Métricas e arquivos gerados

As imagens são normalizadas em [0,1]. O ruído gaussiano tem desvio padrão 0,2, com clipping. O alvo permanece a imagem limpa. Validação e teste usam realizações fixas de ruído; o treino recebe novas realizações por batch.

Os checkpoints são escolhidos pela validação. O teste é avaliado ao final; como o limite de épocas foi ampliado após a primeira consulta ao teste, a comparação entre rodadas é exploratória.

| Arquivo | Conteúdo |
| --- | --- |
| `config.json` | Parâmetros, versões, hardware, tamanhos e hashes dos dados, script e arquivo de índices carregado |
| `split_indices.pt` | Índices relativos ao treino e teste oficiais |
| `dense.pt`, `conv.pt` | Pesos do melhor checkpoint de cada modelo |
| `dense_history.json`, `conv_history.json` | Perdas e métricas de validação por época |
| `metrics.json`, `metrics.csv` | Métricas de teste, parâmetros e tempo de treinamento |
| `reconstructions.png`, `reconstructions.pdf` | Original, entrada ruidosa e reconstruções dos mesmos seis exemplos |
| `learning_curves.png` | Curvas de treino e validação |

A MSE mede o erro médio dos pixels. O PSNR usa `data_range=1` e é calculado por imagem antes da média; para evitar logaritmo de zero, seu cálculo limita a MSE a 1e-12, correspondendo a 120 dB para reconstruções exatas. A MSE reportada não é truncada.

Os tempos incluem treino, validação e salvamento dos checkpoints. Não incluem download ou avaliação final e não constituem um benchmark controlado.

## Avaliar os pesos salvos

Com o ambiente instalado, os modelos podem ser carregados sem retreinar. Execute este trecho na raiz do repositório, em um interpretador ou notebook:

```python
import sys
from pathlib import Path
import torch

sys.path.insert(0, "experimentos")
from experiment import add_noise, evaluate, load_data, make_model

torch.set_num_threads(4)
kind = "conv"  # Troque por "dense" para avaliar o outro modelo.
model = make_model(kind)
weights = torch.load(
    f"results/earlystop_seed42/{kind}.pt",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(weights)
model.eval()

clean, _, _ = load_data(
    Path("data"), 42, False,
    Path("results/earlystop_seed42/split_indices.pt"),
)
noisy = add_noise(clean[2], 0.2, torch.Generator().manual_seed(44))
print(evaluate(model, noisy, clean[2], batch_size=128))
```

O trecho avalia o teste completo em CPU, usando a mesma divisão e a mesma seed de ruído da execução registrada. Pequenas diferenças em relação às métricas CUDA são esperadas. As métricas originais estão em [metrics.json](../results/earlystop_seed42/metrics.json).

## Dados e versões

O dataset não está incluído no Git. Sua fonte é o [repositório dos autores](https://github.com/rois-codh/kmnist), e o download usa o carregador [Torchvision KMNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.KMNIST.html).

As rodadas originais usaram o código do commit `c31cf24`. A versão atual acrescenta o carregamento de índices; novos resultados registram o hash do script executado.

Dados e figuras derivadas seguem CC BY-SA 4.0, com atribuição a CODH e NIJL, DOI 10.20676/00000341. O código deste repositório está licenciado sob a licença [MIT](../LICENSE).
