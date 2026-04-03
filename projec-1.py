import cv2 as cv
import os

capture = cv.VideoCapture(0)
haar_cascade = cv.CascadeClassifier('haar_face.xml')


# label = 'angry'
# os.makedirs(f'dataset/{label}', exist_ok=True)

# # label = 'happy'   # 👈 change this per run
# count = 0

while True:
    isTrue, frame = capture.read()
    if not isTrue:
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    faces_rect = haar_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4
    )
    print(len(faces_rect))
    for (x, y, w, h) in faces_rect:
        # draw rectangle
        cv.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # extract face
        face = gray[y:y+h, x:x+w]
        face = cv.resize(face, (48, 48))

        # show cropped face
        cv.imshow('cropped', face)
        
        # save every 5th frame
    #     if count % 5 == 0:
    #         print("Saving image...", count)
    #         cv.imwrite(f'dataset/{label}/{count}.jpg', face)


    #     count += 1
    # print("Count:", count)

    # show count
    # cv.putText(frame, f'{label}: {count}', (10, 30),
    #            cv.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv.imshow('detected faces', frame)

    # stop when enough images
    # if count >= 150:
    #     break

    if cv.waitKey(10) & 0xFF == ord('d'):
        break
print(os.getcwd())
capture.release()
cv.destroyAllWindows()
