import cv2
import numpy as np

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Couleur à suivre (objet)
lower = np.array([170, 120, 70])
upper = np.array([179, 255, 255])

success, img = cap.read()
canvas = np.zeros_like(img)

prev_x, prev_y = 0, 0
drawColor = (0, 0, 255)
eraserMode = False

# Zones (x1, y1, x2, y2)
eraser_box = (10, 20, 110, 120)
red_box    = (140, 20, 240, 120)
green_box  = (270, 20, 370, 120)
blue_box   = (400, 20, 500, 120)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)

        if cv2.contourArea(c) > 800:
            x, y, w, h = cv2.boundingRect(c)
            cx, cy = x + w // 2, y + h // 2

            # 🧽 Gomme
            if eraser_box[0] < cx < eraser_box[2] and eraser_box[1] < cy < eraser_box[3]:
                eraserMode = True

            # 🎨 Couleurs
            elif red_box[0] < cx < red_box[2] and red_box[1] < cy < red_box[3]:
                drawColor = (0, 0, 255)
                eraserMode = False
            elif green_box[0] < cx < green_box[2] and green_box[1] < cy < green_box[3]:
                drawColor = (0, 255, 0)
                eraserMode = False
            elif blue_box[0] < cx < blue_box[2] and blue_box[1] < cy < blue_box[3]:
                drawColor = (255, 0, 0)
                eraserMode = False

            # ✏️ Dessin / Gomme
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = cx, cy

            if eraserMode:
                cv2.line(canvas, (prev_x, prev_y), (cx, cy), (0, 0, 0), 40)
            else:
                cv2.line(canvas, (prev_x, prev_y), (cx, cy), drawColor, 6)

            prev_x, prev_y = cx, cy
            cv2.circle(img, (cx, cy), 10, (255, 255, 255), -1)
    else:
        prev_x, prev_y = 0, 0

    # 🧽🎨 Dessin des boutons
    cv2.rectangle(img, eraser_box[:2], eraser_box[2:], (200, 200, 200), -1)
    cv2.putText(img, "ERASE", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    cv2.rectangle(img, red_box[:2], red_box[2:], (0, 0, 255), -1)
    cv2.rectangle(img, green_box[:2], green_box[2:], (0, 255, 0), -1)
    cv2.rectangle(img, blue_box[:2], blue_box[2:], (255, 0, 0), -1)

    img = cv2.add(img, canvas)

    cv2.imshow("Virtual Painter", img)
    cv2.imshow("Mask", mask)

    key = cv2.waitKey(1)
    if key == ord('c'):
        canvas = np.zeros_like(canvas)
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
