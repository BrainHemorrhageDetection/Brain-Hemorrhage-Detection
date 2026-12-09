import numpy as np
import cv2 as cv
import cv2
import os
import pydicom
from numpy import matlib
from AOA import AOA
from FLO import FLO
from Global_vars import Global_vars
from Image_results import Image_Results
from Model_CNN_Yolo import Model_CNN_Yolo
from Model_FPN_DATEUpp import Model_FPN_DATEUpp
from Model_ResAttU_Net import Model_ResAttU_Net
from Model_UNet import Model_UNet
from PROPOSED import PROPOSED
from Plot_AI import Plot_AI
from SAA import SAA
from SCO import SCO
from objective_function import Objfun
from plot_Segment import plot_results_seg, Plot_Fitness, Plot_new

# Read Dataset1 and Generate Groundtruth
an = 0
if an == 1:
    Images = []
    masks = []
    dir = './Datasets/Dataset1/Patients_CT/'
    dir_list = os.listdir(dir)
    for i in range(len(dir_list)):
        file = dir + dir_list[i] + '/'
        dirlist1 = os.listdir(file)
        for j in range(len(dirlist1)):
            file1 = file + dirlist1[j] + '/'
            if 'brain' in dirlist1[j]:
                dirlist2 = os.listdir(file1)
                for k in range(len(dirlist2)):
                    file2 = file1 + dirlist2[k]
                    if 'HGE' in dirlist2[k]:
                        pass
                    else:
                        read = cv.imread(file2)
                        Gray_image = cv.cvtColor(read,cv.COLOR_RGB2GRAY)
                        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                        img_clahe = clahe.apply(Gray_image)
                        # 2. Brain mask (remove skull by simple thresholding)
                        _, brain_mask = cv2.threshold(img_clahe, 30, 255, cv2.THRESH_BINARY)
                        brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                        # 3. Apply brain mask to suppress skull and background
                        brain_only = cv2.bitwise_and(img_clahe, brain_mask)
                        # 4. Threshold for hemorrhage region (light gray in brain area)
                        lower_hemo = 115
                        upper_hemo = 145
                        hemo_mask = cv2.inRange(brain_only, lower_hemo, upper_hemo)
                        # 5. Morphological refinement (remove noise, fill small gaps)
                        kernel = np.ones((3, 3), np.uint8)
                        hemo_mask = cv2.morphologyEx(hemo_mask, cv2.MORPH_OPEN, kernel)
                        hemo_mask = cv2.morphologyEx(hemo_mask, cv2.MORPH_CLOSE, kernel)
                        num_labels, labels_im = cv2.connectedComponents(hemo_mask)
                        if num_labels > 1:
                            largest_component = 1 + np.argmax(np.bincount(labels_im.flat)[1:])
                            hemo_mask = np.uint8(labels_im == largest_component) * 255
                        read = cv.resize(read,[128,128])
                        mask = cv.resize(hemo_mask,[128,128])
                        Images.append(read)
                        masks.append(mask)
    Images = np.asarray(Images)
    masks = np.asarray(masks)
    np.save('Images_1.npy',Images)
    np.save('Ground_Truth_1.npy',masks)

# Read Dataset2 and Generate Groundtruth
an = 0
if an == 1:
    Images = []
    masks = []
    dir = './Datasets/Dataset2/brain hemorrhage detection.v1i.yolokeras/'
    dir_list = os.listdir(dir)
    for i in range(len(dir_list)):
        file = dir + dir_list[i] + '/'
        dir_list1 = os.listdir(file)
        for j in range(len(dir_list1)):
            file1 = file + dir_list1[j]
            if '.jpg' in dir_list1[j]:
                read = cv.imread(file1)
                Gray_image = cv.cvtColor(read, cv.COLOR_RGB2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                img_clahe = clahe.apply(Gray_image)
                # 2. Brain mask (remove skull by simple thresholding)
                _, brain_mask = cv2.threshold(img_clahe, 30, 255, cv2.THRESH_BINARY)
                brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                # 3. Apply brain mask to suppress skull and background
                brain_only = cv2.bitwise_and(img_clahe, brain_mask)
                # 4. Threshold for hemorrhage region (light gray in brain area)
                lower_hemo = 115
                upper_hemo = 145
                hemo_mask = cv2.inRange(brain_only, lower_hemo, upper_hemo)
                # 5. Morphological refinement (remove noise, fill small gaps)
                kernel = np.ones((3, 3), np.uint8)
                hemo_mask = cv2.morphologyEx(hemo_mask, cv2.MORPH_OPEN, kernel)
                hemo_mask = cv2.morphologyEx(hemo_mask, cv2.MORPH_CLOSE, kernel)
                num_labels, labels_im = cv2.connectedComponents(hemo_mask)
                if num_labels > 1:
                    largest_component = 1 + np.argmax(np.bincount(labels_im.flat)[1:])
                    hemo_mask = np.uint8(labels_im == largest_component) * 255
                read = cv.resize(read, [128, 128])
                mask = cv.resize(hemo_mask, [128, 128])
                Images.append(read)
                masks.append(mask)
    Images = np.asarray(Images)
    masks = np.asarray(masks)
    np.save('Images_2.npy', Images)
    np.save('Ground_Truth_2.npy', masks)

# Read Dataset3 and Generate Groundtruth
an = 0
if an == 1:
    Images = []
    masks = []
    dir = './Datasets/Dataset3/Brain CT Hemorrhage Detection/'
    dir_list = os.listdir(dir)
    for i in range(len(dir_list)):
        file = dir + dir_list[i] + '/'
        if '.txt' in dir_list[i]:
            pass
        else:
            dir_list1 = os.listdir(file)
            for j in range(len(dir_list1)):
                file1 = file + dir_list1[j]
                read = pydicom.dcmread(file1)
                Gray_image = read.pixel_array
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                img_clahe = clahe.apply(Gray_image.astype('uint8'))
                # 2. Brain mask (remove skull by simple thresholding)
                _, brain_mask = cv2.threshold(img_clahe, 30, 255, cv2.THRESH_BINARY)
                brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                # 3. Apply brain mask to suppress skull and background
                brain_only = cv2.bitwise_and(img_clahe, brain_mask)
                # 4. Threshold for hemorrhage region (light gray in brain area)
                lower_hemo = 115
                upper_hemo = 145
                hemo_mask = cv2.inRange(brain_only, lower_hemo, upper_hemo)
                # 5. Morphological refinement (remove noise, fill small gaps)
                kernel = np.ones((3, 3), np.uint8)
                hemo_mask = cv2.morphologyEx(hemo_mask, cv2.MORPH_OPEN, kernel)
                hemo_mask = cv2.morphologyEx(hemo_mask, cv2.MORPH_CLOSE, kernel)
                num_labels, labels_im = cv2.connectedComponents(hemo_mask)
                if num_labels > 1:
                    largest_component = 1 + np.argmax(np.bincount(labels_im.flat)[1:])
                    hemo_mask = np.uint8(labels_im == largest_component) * 255
                Gray_image = cv.resize(Gray_image, [128, 128])
                mask = cv.resize(hemo_mask, [128, 128])
                Images.append(Gray_image.astype('uint8'))
                masks.append(mask)
    Images = np.asarray(Images)
    masks = np.asarray(masks)
    np.save('Images_3.npy', Images)
    np.save('Ground_Truth_3.npy', masks)

# Optimization for Segmentation
an = 0
if an == 1:
    Bests = []
    Fitn = []
    for i in range(3):
        Images = np.load('Images_'+str(i+1)+'.npy',allow_pickle=True)
        Gt = np.load('Ground_Truth_'+str(i+1)+'.npy',allow_pickle=True)
        Global_vars.Images = Images
        Global_vars.Gt = Gt
        Npop = 10
        Chlen = 3
        xmin = matlib.repmat(np.asarray([5, 0.01, 100]), Npop, 1)
        xmax = matlib.repmat(np.asarray([255, 0.99, 500]), Npop, 1)
        initsol = np.zeros((xmax.shape))
        for p1 in range(Npop):
            for p2 in range(xmax.shape[1]):
                initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
        fname = Objfun
        Max_iter = 50

        print("AOA...")
        [bestfit1, fitness1, bestsol1, time1] = AOA(initsol, fname, xmin, xmax, Max_iter)

        print("SCO...")
        [bestfit2, fitness2, bestsol2, time2] = SCO(initsol, fname, xmin, xmax, Max_iter)

        print("SAA...")
        [bestfit3, fitness3, bestsol3, time3] = SAA(initsol, fname, xmin, xmax, Max_iter)

        print("FLO...")
        [bestfit4, fitness4, bestsol4, time4] = FLO(initsol, fname, xmin, xmax, Max_iter)

        print("PROPOSED")
        [bestfit5, fitness5, bestsol5, time5] = PROPOSED(initsol, fname, xmin, xmax, Max_iter)

        sols = [bestsol1, bestsol2, bestsol3, bestsol4, bestsol5]
        Fit = [fitness1.ravel(), fitness2.ravel(), fitness3.ravel(), fitness4.ravel(), fitness5.ravel()]
        Bests.append(sols)
        Fitn.append(Fit)
    np.save('Bestsol.npy', np.asarray(Bests))
    np.save('Fitness.npy', np.asarray(Fitn))

# Segmentation Comparison
an = 0
if an == 1:
    Eval_all = []
    Segms = []
    Images1= []
    Images2 = []
    Images3 = []
    Images4 = []
    for i in range(3):
        Images = np.load('Images_' + str(i + 1) + '.npy', allow_pickle=True)
        GT = np.load('Ground_Truth_' + str(i + 1) + '.npy', allow_pickle=True)
        Sol = np.load('Bestsol.npy',allow_pickle=True)[i]
        Activation_Function = ['Linear', 'Relu', 'Tanh', 'Softmax', 'Sigmoid']
        Eval_ = []
        for Acty in range(len(Activation_Function)):
            EVAL = np.zeros((10, 14))
            per = round(Images.shape[0] * 0.75)
            Eval = np.zeros((10, 3))
            train_data = Images[:per]
            train_target = GT[:per]
            test_data = Images[per:]
            test_target = GT[per:]
            for j in range(len(Sol)):
                Eval[j, :], Seg = Model_FPN_DATEUpp(train_data, train_target, test_data, test_target,Sol[j])
            Eval[5:], Image1 = Model_ResAttU_Net(train_data, train_target, test_data, test_target)
            Eval[6, :], Image2 = Model_UNet(train_data, train_target, test_data, test_target)
            Eval[7:], Image3 = Model_CNN_Yolo(train_data, train_target, test_data, test_target)
            Eval[8, :], Image4 = Model_FPN_DATEUpp(train_data, train_target, test_data, test_target)
            Eval[9, :], Image5 = Eval[4, :]
            np.save('Segmented_'+str(i+1)+'.npy', Image5)
            np.save('ResAttUnets_'+str(i+1)+'.npy', Images1)
            np.save('Unets_'+str(i+1)+'.npy', Images2)
            np.save('Cnn_Yolos_'+str(i+1)+'.npy', Images3)
            np.save('FPN_DATEUs_'+str(i+1)+'.npy', Images4)
            Eval_.append(Eval)
        Eval_all.append(Eval_)
    np.save('Eval_Act.npy', np.asarray(Eval_all))


plot_results_seg()
Plot_new()
Plot_Fitness()
Image_Results()
Plot_AI()
