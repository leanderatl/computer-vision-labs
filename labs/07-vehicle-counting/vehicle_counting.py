import cv2
import time
from pathlib import Path
from ultralytics import YOLO

# Configuracoes do experimento
PASTA_VIDEOS = Path("Videos")
NOME_VIDEO = "video_street01"
VIDEO_SAIDA = "yolo_contagem_afastamento.mp4"

CONFIANCA = 0.50
CLASSES_VEICULOS = [1, 2, 3, 5, 7]
POSICAO_LINHA = 0.85
MARGEM_PIXELS = 8

# Localizar video de entrada
extensoes = [".mp4", ".avi", ".mov", ".mkv"]

video_entrada = next(
    (
        PASTA_VIDEOS / (NOME_VIDEO + ext)
        for ext in extensoes
        if (PASTA_VIDEOS / (NOME_VIDEO + ext)).is_file()
    ),
    None
)

if video_entrada is None:
    raise FileNotFoundError(
        "Video nao encontrado na pasta Videos."
    )

# Carregar modelo
model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(str(video_entrada))

if not cap.isOpened():
    raise RuntimeError("Erro ao abrir o video.")

largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fps_original = cap.get(cv2.CAP_PROP_FPS)

if fps_original <= 0:
    fps_original = 25.0

linha_y = int(altura * POSICAO_LINHA)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    VIDEO_SAIDA,
    fourcc,
    fps_original,
    (largura, altura)
)

if not out.isOpened():
    cap.release()
    raise RuntimeError("Erro ao criar video de saida.")

# Controle de rastreamento
posicoes_anteriores = {}
ids_contados = set()

total_veiculos = 0
frames_processados = 0

inicio = time.perf_counter()

print("\nIniciando contagem de veiculos...")
print("Linha Y:", linha_y)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=CONFIANCA,
        classes=CLASSES_VEICULOS,
        verbose=False
    )

    annotated = frame.copy()
    caixas = results[0].boxes

    cv2.line(
        annotated,
        (0, linha_y),
        (largura, linha_y),
        (0, 255, 255),
        3
    )

    if caixas is not None and caixas.id is not None:
        coordenadas = caixas.xyxy.cpu().numpy()
        ids = caixas.id.int().cpu().tolist()
        classes = caixas.cls.int().cpu().tolist()

        for caixa, id_objeto, classe in zip(
            coordenadas, ids, classes
        ):
            x1, y1, x2, y2 = map(int, caixa)

            cx = (x1 + x2) // 2
            cy = y2

            nome = model.names[classe]

            anterior = posicoes_anteriores.get(id_objeto)

            if (
                anterior is not None
                and id_objeto not in ids_contados
            ):
                if (
                    anterior > linha_y + MARGEM_PIXELS
                    and cy <= linha_y + MARGEM_PIXELS
                ):
                    total_veiculos += 1
                    ids_contados.add(id_objeto)

                    print(
                        "VEICULO CONTABILIZADO:",
                        nome,
                        "| ID:",
                        id_objeto,
                        "| TOTAL:",
                        total_veiculos
                    )

            posicoes_anteriores[id_objeto] = cy

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            texto = "{} | ID {}".format(
                nome.upper(),
                id_objeto
            )

            cv2.putText(
                annotated,
                texto,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.circle(
                annotated,
                (cx, cy),
                6,
                (0, 0, 255),
                -1
            )

    cv2.rectangle(
        annotated,
        (10, 10),
        (390, 95),
        (20, 20, 20),
        -1
    )

    cv2.putText(
        annotated,
        "VEICULOS AFASTANDO:",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated,
        "TOTAL: {}".format(total_veiculos),
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2
    )

    out.write(annotated)
    frames_processados += 1

    if frames_processados % 50 == 0:
        print(
            "Frames processados:",
            frames_processados
        )

tempo_total = time.perf_counter() - inicio

cap.release()
out.release()

fps_processamento = (
    frames_processados / tempo_total
    if tempo_total > 0
    else 0
)

print("\n========== RESULTADOS ==========")
print("Veiculos contabilizados:", total_veiculos)
print("Frames processados:", frames_processados)
print("Tempo:", round(tempo_total, 2), "segundos")
print("FPS:", round(fps_processamento, 2))
print("Video salvo:", VIDEO_SAIDA)
print("================================")
