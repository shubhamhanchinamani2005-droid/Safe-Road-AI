import cv2
import road_detector

img = cv2.imread("dataset/pothole/1.jpeg")
print(road_detector.validate_and_classify_road_damage(img))
