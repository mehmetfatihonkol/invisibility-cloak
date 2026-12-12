import cv2
import numpy as np

cap = cv2.VideoCapture(0)  # kamerayı aç
PENCERE = "Harry Potter Gorunmezlik Pelerini"


# 1) boş oda -> temiz arka plan
def capture_background(n=60):
    frames = [cap.read()[1] for _ in range(n)]
    return np.median(frames, axis=0).astype(np.uint8)


# 2) BGR -> HSV, sadece maviyi ayır
def cloak_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    blue = (100, 80, 40), (130, 255, 255)
    mask = cv2.inRange(hsv, *blue)
    return mask  # beyaz = pelerin, siyah = geri kalan


# 3) maskeyi temizle + kenarları yumuşat
def clean(mask):
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.dilate(mask, k, iterations=3)
    return cv2.GaussianBlur(mask, (21, 21), 0) / 255


# 4) pelerinin yerine arka planı koy
def make_invisible(frame, bg, alpha):
    a = alpha[..., None]
    return (bg * a + frame * (1 - a)).astype(np.uint8)


input("Kadrajdan çık ve Enter'a bas...")
background = capture_background()

while True:
    frame = cap.read()[1]
    alpha = clean(cloak_mask(frame))
    cv2.imshow(PENCERE, make_invisible(frame, background, alpha))
    if cv2.waitKey(1) == ord("q"):  # q = çıkış
        break

cap.release()
cv2.destroyAllWindows()
