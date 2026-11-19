# Histórico de Experimentos

## Laboratório 07 — Rastreamento e contagem de veículos

### Objetivo

Desenvolver um algoritmo capaz de detectar, rastrear e contabilizar veículos que atravessam uma linha virtual em um vídeo.

### Tecnologias

- Python 3.12
- Ultralytics YOLO11n
- ByteTrack
- OpenCV
- PyTorch (CPU)

### Configuração

Vídeo de teste: video_street01.mp4

Classes monitoradas:
- Bicicletas
- Carros
- Motocicletas
- Ônibus
- Caminhões

Confiança mínima: 0.50

### Experimento 1 — Rastreamento

Resultado:
- 229 frames processados
- 22 identificadores distintos observados
- Tempo de processamento: 26,51 segundos
- Desempenho: 8,64 FPS

Status: DRS

### Experimento 2 — Linha virtual em 50%

Resultado: nenhum cruzamento contabilizado.

Status: NDRS

Diagnóstico: a posição da linha e a lógica inicial não produziram contagens no vídeo testado.

### Experimento 3 — Linha virtual em 65%

Resultado: um cruzamento contabilizado.

Status: ajuste necessário

Diagnóstico: a linha ainda não estava posicionada adequadamente para capturar os cruzamentos desejados.

### Experimento 4 — Linha virtual em 85%

Configuração:
- Linha horizontal em 85% da altura
- Direção monitorada: de baixo para cima
- Margem de referência: 8 pixels
- Rastreamento por identificador

Resultado: cinco cruzamentos contabilizados.

Validação visual: o contador aumentou quando os veículos atravessaram a linha amarela.

Status: DRS

### Limitações

- O resultado foi validado visualmente em um vídeo.
- Ainda não foi calculada uma métrica formal de precisão.
- Oscilações nas caixas de detecção podem afetar a contagem.
- Objetos detectados somente após cruzarem a linha podem não ser contabilizados.
- O desempenho em outros cenários ainda precisa ser avaliado.

### Próxima evolução

Implementar contagem individual por categoria de veículo, melhorar a lógica de cruzamento e exportar os eventos para CSV.
