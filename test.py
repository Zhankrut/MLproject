import cv2
import numpy as np
from tensorflow.keras.models import load_model
def run_detection():


    model = load_model("./best_model.keras")

    labels_dict = {0: 'without mask', 1: 'mask'}
    color_dict = {0: (0, 0, 255), 1: (0, 255, 0)}

    size = 4
    webcam = cv2.VideoCapture(0)

    classifier = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    while True:
        rval, im = webcam.read()
        im = cv2.flip(im, 1)

        mini = cv2.resize(im, (im.shape[1] // size, im.shape[0] // size))
        faces = classifier.detectMultiScale(mini)

        for f in faces:
            (x, y, w, h) = [v * size for v in f]
            face_img = im[y:y+h, x:x+w]
            resized = cv2.resize(face_img, (150, 150))
            normalized = resized / 255.0
            reshaped = np.reshape(normalized, (1, 150, 150, 3))

            result = model.predict(reshaped)
            label = 1 if result[0][0] > 0.5 else 0


            cv2.rectangle(im, (x, y), (x+w, y+h), color_dict[label], 2)
            cv2.rectangle(im, (x, y-40), (x+w, y), color_dict[label], -1)
            cv2.putText(im, labels_dict[label], (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('LIVE', im)
        if cv2.waitKey(10) == 27:
            break

    webcam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_detection()
