import cv2 as cv
import numpy as np
from tensorflow.keras.models import load_model

try:

    model = load_model('emotion_model.keras')
    print('model loaded successfully')
except:
    print('model not loaded')

CATEGORIES = ['happy','sad','angry']

haar_cascade = cv.CascadeClassifier('haar_face.xml')


capture = cv.VideoCapture(0)

while True:
    isTrue, frame = capture.read()
    if not isTrue:
        break
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    face_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1,minNeighbors=5)

    for (x,y,w,h) in face_rect:
        #draw rec
        cv.rectangle(frame, (x,y),(x+w,y+h) ,(0,255,0),thickness=2)

        #capture image
        face = gray[y:y+h,x:x+w]
        if face.size==0:
            continue

        face = cv.resize(face, (48,48))

        #preprocess
        face = face.astype('float32') /255.0
        face = np.reshape(face,(1,48,48,1))
        # print("Shape:", face.shape)

        #predict
        prediction = model.predict(face, verbose=0)
        label = CATEGORIES[np.argmax(prediction)]

        #show label
        cv.putText(frame, label, (x,y-10), cv.FONT_HERSHEY_SIMPLEX, 1 ,(0,255,0), 2)

    cv.imshow('emption detection',frame)
    if cv.waitKey(10) & 0xFF==ord('d'):
        break

capture.release()
cv.destroyAllWindows()