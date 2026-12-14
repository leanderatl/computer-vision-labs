# LAB 08 - Haar Cascade Experimental Analysis

![Python](https://img.shields.io/badge/Python-3.12.7-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11.0-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.2.6-013243?logo=numpy&logoColor=white)
![PowerShell](https://img.shields.io/badge/PowerShell-Automation-5391FE)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classical-orange)
![Status](https://img.shields.io/badge/Experiments-Completed-success)

## 1. Overview

Laboratório experimental de Visão Computacional dedicado
à avaliação e otimização dos parâmetros de inferência de
classificadores em cascata previamente treinados.

O estudo contempla a detecção de veículos, relógios e
corpos inteiros, investigando o impacto do pré-processamento
e dos parâmetros de detecção sobre os resultados.

Não foi realizado treinamento, retreinamento ou fine-tuning.

## 2. Objectives

- Avaliar classificadores previamente treinados.
- Investigar parâmetros de inferência.
- Comparar técnicas de pré-processamento.
- Identificar limitações algorítmicas.
- Registrar resultados positivos e negativos.
- Consolidar uma implementação parametrizável.
- Promover a reprodutibilidade experimental.

## 3. Theoretical Background

O método Viola-Jones combina características Haar,
imagens integrais, AdaBoost e classificadores em cascata.

A abordagem permite eliminar progressivamente regiões
improváveis e identificar regiões candidatas à presença
de objetos.

A arquitetura específica dos arquivos XML externos
depende de seu processo original de treinamento.

## 4. Experimental Environment

| Component | Version |
|---|---|
| Python | 3.12.7 |
| OpenCV | 4.11.0 |
| NumPy | 2.2.6 |
| Operating System | Windows |
| Automation | PowerShell |
| Virtual Environment | .venv-haar |

Um ambiente virtual independente foi utilizado para
preservar o ambiente destinado aos experimentos com YOLO.

## 5. Experimental Methodology

Os experimentos foram conduzidos mediante alterações
controladas dos parâmetros de inferência.

### DRS/NDRS Protocol

- DRS: Deu Resultado Esperado.
- DRS parcial: resultado parcialmente alcançado.
- NDRS técnico: falha de execução ou implementação.
- NDRS experimental: hipótese de melhoria não confirmada.

Resultados negativos são mantidos como evidências
do processo experimental.

## 6. Vehicle Detection

Classifier: cars.xml

| Experiment | Scale Factor | Min Neighbors | Min Size | Candidates | Latency (ms) |
|---|---:|---:|---|---:|---:|
| Baseline | 1.10 | 3 | 30x30 | 2 | 1915.38 |
| Experiment 02.3 | 1.05 | 3 | 30x30 | 6 | 601.22 |
| Experiment 02.4 | 1.05 | 2 | 30x30 | 9 | 531.81 |
| Experiment 02.5 | 1.05 | 2 | 20x20 | 9 | 558.55 |

### Results

- Aumento de 350% na quantidade de detecções candidatas.
- Redução observada de 72,24% na latência entre o baseline
  e o experimento 02.4.
- A redução do tamanho mínimo não produziu ganho adicional.

A quantidade de bounding boxes não representa
necessariamente a quantidade de veículos corretamente
identificados.

Os tempos correspondem a execuções individuais,
sem validação estatística de desempenho.

## 7. Clock Detection

Classifier: clocks.xml

A imagem experimental contém nove relógios.

| Experiment | Scale Factor | Min Neighbors | Preprocessing | TP | FN | Recall |
|---|---:|---:|---|---:|---:|---:|
| Baseline | 1.10 | 3 | Grayscale | 4 | 5 | 44.44% |
| Experiment 03.2 | 1.05 | 3 | Grayscale | 4 | 5 | 44.44% |
| Experiment 03.3 | 1.05 | 2 | Grayscale | 5 | 4 | 55.56% |
| Experiment 03.4 | 1.05 | 2 | Equalization | 5 | 4 | 55.56% |
| Experiment 03.5 | 1.05 | 2 | CLAHE | 6 | 3 | 66.67% |

### Evaluation Metrics

| Metric | Baseline | Final |
|---|---:|---:|
| True Positives | 4 | 6 |
| False Positives | 0 | 0 |
| False Negatives | 5 | 3 |
| Precision | 100% | 100% |
| Recall | 44.44% | 66.67% |
| F1-Score | 61.54% | 80.00% |

O CLAHE apresentou o melhor resultado observado,
com aumento relativo de 50% no recall.

As métricas foram estimadas por correspondência visual
em uma única imagem, sem cálculo formal de IoU.

## 8. Full Body Detection

Classifier: fullbody.xml

| Experiment | Image | Observation |
|---|---|---|
| 04.1 | people1.jpg | Oclusão e enquadramento desfavoráveis |
| 04.2 | people2.jpg | Detecção parcial e incorreta |
| 04.3 | people2.jpg | Sem melhoria significativa |
| 04.4 | people3.jpg | Nove bounding boxes |
| 04.5 | people3.jpg | Sem melhoria significativa |

A presença de nove bounding boxes em uma imagem com
nove pessoas não comprova nove detecções corretas.

Foram observados deslocamentos, sobreposições e
enquadramentos parciais.

## 9. Selected Configurations

| Object | Scale Factor | Min Neighbors | Min Size | Preprocessing |
|---|---:|---:|---|---|
| Vehicles | 1.05 | 2 | 30x30 | Grayscale |
| Clocks | 1.05 | 2 | 30x30 | CLAHE |
| Full Body | 1.05 | 3 | 30x60 | Grayscale |

As configurações foram selecionadas com base nos
resultados observados nas amostras experimentais.

Não representam parâmetros universalmente ótimos.

## 10. Engineering Challenges

### OpenCV Compatibility

A API CascadeClassifier não estava disponível no
ambiente OpenCV 5.1.0 utilizado inicialmente.

A solução adotada foi criar um ambiente independente
com OpenCV 4.11.0.

### Unicode Paths

Foram identificadas dificuldades no carregamento de
arquivos em caminhos contendo caracteres acentuados.

A implementação utiliza:

- pathlib para gerenciamento de caminhos.
- NumPy e imdecode para leitura de imagens.
- Diretórios temporários para carregamento dos XML.
- imencode para exportação das imagens.

## 11. Execution

Execute os comandos a partir do diretório do LAB 08.

Install dependencies in a dedicated virtual environment:

    python -m pip install -r requirements.txt

Example of clock detection:

    python scripts/haar_detection.py --image "C:\dataset\clock.jpg" --cascade "C:\classifiers\clocks.xml" --scale-factor 1.05 --min-neighbors 2 --min-width 30 --min-height 30 --preprocess clahe --output "C:\temp\clock-experiment" --show

Os caminhos são ilustrativos e devem ser substituídos
pelos caminhos reais dos arquivos.

## 12. Output

A implementação consolidada exporta:

- detection.png: imagem com bounding boxes.
- metrics.json: parâmetros, coordenadas e latências.

A quantidade de detecções exige validação visual
antes de ser interpretada como quantidade de acertos.

## 13. Limitations

- Conjunto experimental reduzido.
- Ausência de validação independente.
- Ausência de anotações formais de ground truth.
- Ausência de avaliação por IoU.
- Ausência de benchmark estatístico de latência.
- Sensibilidade à oclusão e variações de postura.
- Generalização não comprovada.

## 14. Dataset and Classifier Licensing

As imagens e os classificadores XML utilizados nos
exercícios foram fornecidos como materiais educacionais.

Esses arquivos não são redistribuídos neste laboratório
enquanto suas permissões de distribuição não forem
confirmadas.

## 15. Conclusion

Os experimentos demonstraram que alterações nos
parâmetros de inferência e nas técnicas de
pré-processamento podem modificar significativamente
o comportamento de classificadores previamente treinados.

A metodologia também permitiu identificar limitações
do algoritmo e hipóteses de melhoria não confirmadas.

O laboratório possui finalidade educacional e não
constitui uma solução validada para produção.

## 16. References

- VIOLA, P.; JONES, M. Rapid Object Detection using a
  Boosted Cascade of Simple Features. CVPR, 2001.
- OpenCV Documentation:
  https://docs.opencv.org/4.11.0/
- NumPy Documentation:
  https://numpy.org/doc/

---

Developed by Leandro Carneiro.

Computer Vision and Machine Learning Studies.