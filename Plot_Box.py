import cv2
import matplotlib.pyplot as plt
import numpy as np

# # Load the JPG image
# image = cv2.imread('./Datasets/Dataset2/brain hemorrhage detection.v1i.yolokeras/test/120_14_jpg.rf.d7e3a24d644ddae77b1292f5ddc80bc7.jpg')
#
# # Convert BGR to RGB for matplotlib display
# image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#
# # Bounding box coordinates
# x_min, y_min, x_max, y_max = 440,378,473,421
#
# # Draw rectangle on the image
# cv2.rectangle(image_rgb, (x_min, y_min), (x_max, y_max), color=(255, 0, 0), thickness=2)
#
# # Display the image with the bounding box
# plt.imshow(image_rgb)
# plt.axis('off')
# plt.title("Annotated Image")
# plt.show()
an = 1
if an == 1 :
    images = np.load('Images_3.npy',allow_pickle=True)
    gt = np.load('Ground_Truth_3.npy',allow_pickle=True)
    for i in range(1010,1020):
        image = images[i]
        gts = gt[i]
        image = cv2.resize(image,[512,512])
        gts = cv2.resize(gts,[512,512])
        cv2.imwrite('./Segmented/Images_'+str(i+1)+'.png',image)
        cv2.imwrite('./Segmented/Gts_' + str(i + 1) + '.png', gts)