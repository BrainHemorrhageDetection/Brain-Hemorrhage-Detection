import os
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt


def Image_Results():
    for a in range(3): # Dataset
        image = np.load('Images_'+str(a+1)+'.npy',allow_pickle=True)
        Resunet = np.load('ResAttUnets_'+str(a+1)+'.npy',allow_pickle=True)
        unet = np.load('Unets_'+str(a+1)+'.npy',allow_pickle=True)
        Cnn_yolo = np.load('Cnn_Yolos_'+str(a+1)+'.npy',allow_pickle=True)
        Fpn_dateu = np.load('FPN_DATEUs_'+str(a+1)+'.npy',allow_pickle=True)
        seg = np.load('Segmented_'+str(a+1)+'.npy', allow_pickle=True)
        GT = np.load('Ground_Truth_'+str(a+1)+'.npy',allow_pickle=True)
        for j in range(5): #Images
            img = image[j]
            res = Resunet[j]
            unets = unet[j]
            Cnn_yolos = Cnn_yolo[j]
            Fpn_dateus = Fpn_dateu[j]
            gt = GT[j]
            segm = seg[j]
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 6, 1)
            plt.title("Original")
            plt.imshow(img, cmap='gray')

            plt.subplot(1, 6, 2)
            plt.title("ResAttnUnet")
            plt.imshow(res, cmap='gray')

            plt.subplot(1, 6, 3)
            plt.title("Unet")
            plt.imshow(unets, cmap='gray')

            plt.subplot(1, 6, 4)
            plt.title("CNN_YOLO")
            plt.imshow(Cnn_yolos, cmap='gray')

            plt.subplot(1, 6, 5)
            plt.title("FPN_DATEU++")
            plt.imshow(Fpn_dateus, cmap='gray')

            plt.subplot(1, 6, 6)
            plt.title("PROPOSED")
            plt.imshow(segm, cmap='gray')
            cv.imwrite('./Journ_03_12_2026/Results/Images/Dataset'+str(a+1)+'Original_' + str(j + 1) + '.jpg', img)
            cv.imwrite('./Journ_03_12_2026/Results/Images/Dataset' + str(a + 1) + 'Resunet_' + str(j + 1) + '.jpg', res)
            cv.imwrite('./Journ_03_12_2026/Results/Images/Dataset'+str(a+1)+'unet_' + str(j + 1) + '.jpg',unets)
            cv.imwrite('./Journ_03_12_2026/Results/Images/Dataset'+str(a+1)+'Cnn_yolo_' + str(j + 1) + '.jpg', Cnn_yolos)
            cv.imwrite('./Journ_03_12_2026/Results/Images/Dataset'+str(a+1)+'FPN_DATEU_' + str(j + 1) + '.jpg', Fpn_dateus)
            cv.imwrite('./Journ_03_12_2026/Results/Images/Dataset' + str(a + 1) + 'Segmeted_' + str(j + 1) + '.jpg', segm)  # gt
            cv.imwrite('./Journ_03_12_2026/Results/Images/Dataset' + str(a + 1) + 'Ground_Truth_' + str(j + 1) + '.jpg', gt)
            plt.show()


if __name__ == '__main__':
    Image_Results()