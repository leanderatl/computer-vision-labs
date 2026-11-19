from pathlib import Path
import cv2


def main():
    lab_dir = Path(__file__).resolve().parent

    input_path = lab_dir / "images" / "people1.jpg"
    output_path = lab_dir / "images" / "resultado_faces_lab01.jpg"

    print("========== FACE DETECTION ==========")
    print("OpenCV version:", cv2.__version__)

    image = cv2.imread(str(input_path))

    if image is None:
        raise RuntimeError("Unable to load input image: " + str(input_path))

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    face_cascade = cv2.CascadeClassifier(cascade_path)

    if face_cascade.empty():
        raise RuntimeError("Unable to load Haar Cascade classifier.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for x, y, w, h in faces:
        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    if not cv2.imwrite(str(output_path), image):
        raise RuntimeError("Unable to save output image.")

    print("Faces detected:", len(faces))
    print("Output:", output_path)
    print("Processing completed successfully.")


if __name__ == "__main__":
    main()
