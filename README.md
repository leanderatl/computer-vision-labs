# Computer Vision Labs

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-6236C7)
![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-555555)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PowerShell](https://img.shields.io/badge/PowerShell-5391FE)
![Git](https://img.shields.io/badge/Git-F05032?logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white)
![Labs](https://img.shields.io/badge/Labs-10-success)
![Status](https://img.shields.io/badge/Status-Experimental-orange)

**Visão Computacional e Processamento de Imagens**

Projeto de estudos e desenvolvimento experimental em Inteligência Artificial, com foco em Visão Computacional, detecção de objetos, rastreamento e análise automatizada de vídeos.

**Desenvolvimento:** Leandro Carneiro  
**Identidade do projeto:** Human Imagination Studio

## Objetivo

Documentar a evolução técnica dos algoritmos, desde os fundamentos de processamento de imagens até aplicações de análise inteligente de vídeo.

## Tecnologias

- Python
- OpenCV
- NumPy
- Ultralytics YOLO11
- ByteTrack
- PyTorch
- PowerShell
- Git e GitHub

## Laboratórios

| Laboratório | Tema | Situação |
|---|---|---|
| 01 | Detecção facial com Haar Cascade | Experimento realizado |
| 02 | Detecção de olhos | Experimento realizado |
| 03 | Detecção de veículos | Experimento realizado |
| 04 | Detecção de pessoas | Experimento realizado |
| 05 | Detecção de objetos com YOLO11n | Experimento realizado |
| 06 | Rastreamento de objetos com ByteTrack | Experimento realizado |
| 07 | Contagem de veículos por linha virtual | Experimento validado |
| 08 | [Haar Cascade - Análise e otimização experimental](labs/08-haar-cascade-optimization/README.md) | Experimento reproduzido |
| 09 | [Face Detection Comparison](labs/09-face-detection-comparison) | Haar Cascade, HOG, CNN |
| 10 | [LBPH Face Recognition](labs/10-lbph-face-recognition) | Supervised recognition, deduplication and grid search |

Os códigos-fonte e os registros técnicos serão adicionados progressivamente.

## Destaque experimental - LAB 08

Análise e otimização dos parâmetros de inferência de
classificadores em cascata previamente treinados.

| Indicador | Resultado observado |
|---|---:|
| Detecções candidatas de veículos | 2 para 9 |
| Recall de relógios - baseline | 44,44% |
| Recall de relógios - CLAHE | 66,67% |
| F1-Score de relógios - CLAHE | 80,00% |
| Registros experimentais | 14 |

O laboratório inclui código Python parametrizável,
documentação técnica, métricas em CSV e reprodução
funcional do experimento de detecção de relógios.

As métricas são estimativas experimentais obtidas
por avaliação visual em amostras reduzidas, sem
validação independente ou cálculo formal de IoU.

[Consultar documentação completa do LAB 08](labs/08-haar-cascade-optimization/README.md)

## Demonstração

**HIS - Visão Computacional Training**

Vídeo demonstrativo dos experimentos de Visão Computacional desenvolvidos durante os estudos.

[Assistir ao vídeo](demos/human-imagination-studio/HIS%20-%20Vis%C3%A3o%20Computacional%20Training.mp4)

## Metodologia de validação

Os experimentos seguem um protocolo de avaliação:

- **DRS:** Deu Resultado Esperado.
- **NDRS:** Não Deu Resultado Esperado.

Os resultados inesperados são analisados antes do avanço para a próxima etapa.

A metodologia também distingue:

- **DRS parcial:** resultado parcialmente alcançado.
- **NDRS técnico:** falha de execução ou implementação.
- **NDRS experimental:** hipótese de melhoria não confirmada.

Os resultados negativos são preservados como parte da documentação experimental.

## Estado do projeto

Projeto educacional e experimental em evolução contínua.

Os resultados apresentados não representam, por si só, validação para uso em produção.

---

Human Imagination Studio


<!-- LAB09-START -->

## LAB 09 - Face Detection Algorithm Comparison

[![LAB 09](https://img.shields.io/badge/LAB-09-blue)](labs/09-face-detection-comparison)
![Dlib](https://img.shields.io/badge/Dlib-20.0.1-blue)
![CNN](https://img.shields.io/badge/Deep%20Learning-CNN%20%2B%20MMOD-red)
![Benchmark](https://img.shields.io/badge/Benchmark-160%20inferences-success)

Comparative experimental analysis of Haar Cascade, HOG + SVM
and CNN + MMOD on CPU hardware.

### Research Highlights

| Indicator | Result |
|---|---:|
| Algorithms evaluated | 3 |
| Comparative configurations | 9 |
| Supporting benchmark iterations | 160 |
| Haar detections after ROI and CLAHE | 9/9 |
| HOG mean inference latency | 22.35 ms |
| CNN full-frame mean inference latency | 3322.58 ms |
| CNN ROI observed latency reduction | 95.37% |
| CNN ROI observed speedup | 21.58x |
| IoU between CNN predictions | 1.0000 |

Results are specific to the tested images, hardware and
experimental configurations. Detection metrics rely on
visual inspection.

[Explore LAB 09 - Full Technical Documentation](labs/09-face-detection-comparison/README.md)

<!-- LAB09-END -->


## LAB 10 - LBPH Face Recognition

- 165 original images and 156 unique samples.
- 15 enrolled identities.
- 18 hyperparameter configurations.
- 54 cross-validation training runs.
- 1,998 validation predictions.
- Baseline accuracy: 88.89%.
- Optimized accuracy: 95.56%.
- Optimized macro F1: 95.43%.
- Observed error reduction: 60%.
- CPU-only inference.
- No biometric models or photographs redistributed.

Experimental results are limited to the evaluated
closed-set dataset.
