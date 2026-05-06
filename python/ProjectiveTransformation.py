from dis import dis
import cv2
import os
import numpy as np
from PIL import Image
import math


def ProjTrans(xmin, xmax, ymin, ymax, H):   # H: image -> vehicle
    # from vehicle to image. P for P_vehicle and p for P_image
    P_fl = np.array([xmax, ymax, 1])
    P_fr = np.array([xmax, ymin, 1])
    P_rl = np.array([xmin, ymax, 1])
    P_rr = np.array([xmin, ymin, 1])

    H_inv = np.linalg.inv(H)

    p_fl = np.matmul(H_inv, P_fl)
    p_fr = np.matmul(H_inv, P_fr)
    p_rl = np.matmul(H_inv, P_rl)
    p_rr = np.matmul(H_inv, P_rr)

    p_fl = np.rint(p_fl / p_fl[2])
    p_fr = np.rint(p_fr / p_fr[2])
    p_rl = np.rint(p_rl / p_rl[2])
    p_rr = np.rint(p_rr / p_rr[2])

    p = np.vstack((p_fl[:2], p_fr[:2], p_rl[:2], p_rr[:2]))
    return p


def getcvH(xmin, xmax, ymin, ymax, w, h, H):
    # Get the transform matrix M in cv2 function getPerspectiveTransform.
    # First use H and P_corners to obtain p_corners, then M can be obtained using 2 sets of points in image coordinates

    p = ProjTrans(xmin, xmax, ymin, ymax, H)
    P = np.array([[0, 0], [w, 0], [0, h], [w, h]])
    M = cv2.getPerspectiveTransform(np.array(p).astype(np.float32), np.array(P).astype(np.float32))
    return M


def InvProjTrans(w, h, M, img_pv):
    # w and h are set manually

    img_bv = cv2.warpPerspective(img_pv, M, (w, h))
    return img_bv


def Traj1(delta_f, delta_r, V, lf, lr, x0, y0, phai0, T, wheeltrack):
    i = 1
    a = wheeltrack/2
    b = lf

    x = [x0]
    y = [y0]
    phai = [phai0]
    xl = [x0 + b]
    yl = [y0 + a]
    xr = [x0 + b]
    yr = [y0 - a]
    distl = [0]
    distr = [0]

    #ts = 0.12/max(V, 1)
    ts = 0.12 / np.maximum(V, 1)

    while i < T * 150:
        #beta = math.atan((lf * math.tan(delta_r) + lr * math.tan(delta_f)) / (lf + lr))
        beta = np.arctan((lf * np.tan(delta_r) + lr * np.tan(delta_f)) / (lf + lr))
        #dphai = V * math.cos(beta) / (lf + lr) * (math.tan(delta_f) - math.tan(delta_r))
        dphai = V * np.cos(beta) / (lf + lr) * (np.tan(delta_f) - np.tan(delta_r))
        phai1 = dphai * ts + phai[i - 1]

        # dx = V * math.cos(phai1 + beta)
        # dy = V * math.sin(phai1 + beta)
        dx = V * np.cos(phai1 + beta)
        dy = V * np.sin(phai1 + beta)


        x1 = dx * ts + x[i - 1]
        y1 = dy * ts + y[i - 1]

        x.append(x1)
        y.append(y1)
        phai.append(phai1)

        # xl1 = x1 + b*math.cos(phai1) - a*math.sin(phai1)
        # yl1 = y1 + a*math.cos(phai1) + b*math.sin(phai1)
        # xr1 = x1 + b*math.cos(phai1) + a*math.sin(phai1)
        # yr1 = y1 - a*math.cos(phai1) + b*math.sin(phai1)

        xl1 = x1 + b*np.cos(phai1) - a*np.sin(phai1)
        yl1 = y1 + a*np.cos(phai1) + b*np.sin(phai1)
        xr1 = x1 + b*np.cos(phai1) + a*np.sin(phai1)
        yr1 = y1 - a*np.cos(phai1) + b*np.sin(phai1)



        
        # dl1 = math.sqrt((xl1-xl[i-1])*(xl1-xl[i-1]) + (yl1-yl[i-1])*(yl1-yl[i-1])) + distl[i-1]
        # dr1 = math.sqrt((xr1-xr[i-1])*(xr1-xr[i-1]) + (yr1-yr[i-1])*(yr1-yr[i-1])) + distr[i-1]

        dl1 = np.sqrt((xl1-xl[i-1])*(xl1-xl[i-1]) + (yl1-yl[i-1])*(yl1-yl[i-1])) + distl[i-1]
        dr1 = np.sqrt((xr1-xr[i-1])*(xr1-xr[i-1]) + (yr1-yr[i-1])*(yr1-yr[i-1])) + distr[i-1]


        xl.append(xl1)
        yl.append(yl1)
        xr.append(xr1)
        yr.append(yr1)
        distl.append(dl1)
        distr.append(dr1)

        i += 1

    xy = [xl,yl,xr,yr,distl,distr]
    return xy


def ImgSecExtract(img_bv, xmin, xmax, ymin, ymax, w, h, x_step, y_step, Xs_traj, Ys_traj, num_sec, distance):
    # extract image sections

    Xs_traj = Xs_traj.astype(float)
    Ys_traj = Ys_traj.astype(float)

    xs_traj = ((ymax - Ys_traj) / y_step).astype(np.int64)   # trajectory points in bv coordinate
    ys_traj = ((xmax - Xs_traj) / x_step).astype(np.int64)
    w_sec = h / num_sec   # wide of image sections in unit pixel
    W_sec = (xmax - xmin) / num_sec   # wide of image sections in unit m

    ys_bv_sec = np.arange(h - w_sec / 2, -w_sec / 2, -w_sec).astype(np.int64)   # image section center in bv coord-
    Xs_veh_sec = np.arange(xmin + W_sec / 2, xmax + W_sec / 2, W_sec)   # image section center in vehicle coord-
    Ys_veh_sec = np.interp(Xs_veh_sec.astype(float), Xs_traj, Ys_traj)
    xs_bv_sec = ((ymax - Ys_veh_sec) / y_step).astype(np.int64)
    
    dist = np.interp(Xs_veh_sec.astype(float), Xs_traj, distance.astype(float))

    xtemp = xs_bv_sec

    valid_sec = ((xtemp - w_sec / 2).astype(np.int64) >= 0) * ((xtemp + w_sec / 2).astype(np.int64) < w)
    num_sec_valid = sum(valid_sec)   # number of sections totally in img_bv

    img_sec = np.zeros((int(w_sec), int(w_sec), 3, int(num_sec_valid)))   # image sections
    w1 = int(img_bv.shape[0]/num_sec)
    for i in range(num_sec_valid):
        img_temp = img_bv[int(ys_bv_sec[i] - w_sec / 2):int(ys_bv_sec[i] - w_sec / 2) + int(w_sec),
                          int(xs_bv_sec[i] - w_sec / 2):int(xs_bv_sec[i] - w_sec / 2) + int(w_sec)]
        try:
            img_sec[:, :, :, i] = cv2.resize(img_temp, dsize=(w1,w1))
        except(cv2.error):
            pass

    img_sec.astype(np.uint8)
    return [img_sec, xs_bv_sec, ys_bv_sec, Xs_veh_sec, Ys_veh_sec, dist]


def ImgSecExtract1(img_bv, xmin, xmax, ymin, ymax, w, h, x_step, y_step, Xs_traj, Ys_traj, num_sec, distance):
    # extract image sections

    Xs_traj = Xs_traj.astype(float)
    Ys_traj = Ys_traj.astype(float)

    xs_traj = ((ymax - Ys_traj) / y_step).astype(np.int64)   # trajectory points in bv coordinate
    ys_traj = ((xmax - Xs_traj) / x_step).astype(np.int64)
    w_sec = h / num_sec   # wide of image sections in unit pixel
    W_sec = (xmax - xmin) / num_sec   # wide of image sections in unit m

    ys_bv_sec = np.arange(h - w_sec / 2, -w_sec / 2, -w_sec).astype(np.int64)   # image section center in bv coord-
    Xs_veh_sec = np.arange(xmin + W_sec / 2, xmax + W_sec / 2, W_sec)   # image section center in vehicle coord-
    Ys_veh_sec = np.interp(Xs_veh_sec.astype(float), Xs_traj, Ys_traj)
    xs_bv_sec = ((ymax - Ys_veh_sec) / y_step).astype(np.int64)
    
    dist = np.interp(Xs_veh_sec.astype(float), Xs_traj, distance.astype(float))

    xtemp = xs_bv_sec

    valid_sec = ((xtemp - w_sec / 2).astype(np.int64) >= 0) * ((xtemp + w_sec / 2).astype(np.int64) < w)
    num_sec_valid = sum(valid_sec)   # number of sections totally in img_bv

    # img_sec = np.zeros((int(num_sec_valid), int(w_sec), int(w_sec), 3))   # image sections
    img_sec = np.zeros((int(num_sec_valid), 64, 64, 3))   # image sections
    w1 = int(img_bv.shape[0]/num_sec)
    for i in range(num_sec_valid):
        img_temp = img_bv[int(ys_bv_sec[i] - w_sec / 2):int(ys_bv_sec[i] - w_sec / 2) + int(w_sec),
                          int(xs_bv_sec[i] - w_sec / 2):int(xs_bv_sec[i] - w_sec / 2) + int(w_sec)]
        try:
            # img_sec[i, :, :, :] = cv2.resize(img_temp, dsize=(w1,w1))
            img_sec[i, :, :, :] = cv2.resize(img_temp, dsize=(64,64))
        except(cv2.error):
            pass

    img_sec.astype(np.uint8)
    return [img_sec, xs_bv_sec, ys_bv_sec, Xs_veh_sec, Ys_veh_sec, dist]


def main():
    #################### parameter setting ####################
    xmin, xmax = 6.5, 12.5
    ymin, ymax = -2.25, 2.25
    H = np.array([[ 2.50940759e-04,  2.18161348e-03, -8.99122280e+00],
              [ 2.96795337e-03, -3.99352574e-04, -2.05688743e+00],
              [ 4.39937733e-05, -1.81446600e-03,  1.00000000e+00]])
    

    H_inv = np.linalg.inv(H)

    p = ProjTrans(xmin, xmax, ymin, ymax, H)
    p_fl = (p[0][:]).astype(np.int16)
    p_fr = (p[1][:]).astype(np.int16)
    p_rl = (p[2][:]).astype(np.int16)
    p_rr = (p[3][:]).astype(np.int16)

    print(p_fl, p_fr, p_rl, p_rr)

    #################### load image and transform into bird view ####################
    img = cv2.imread('./img_test/1.jpeg')

    w, h = 300, 400
    x_step = (xmax - xmin) / (h-1)
    y_step = (ymax - ymin) / (w-1)
    M = getcvH(xmin, xmax, ymin, ymax, w, h, H)
    img_bv = InvProjTrans(w, h, M, img)
    print(img_bv.shape)
    img_bv1 = cv2.cvtColor(img_bv, cv2.COLOR_BGR2GRAY)
    print(img_bv1.mean())

    cv2.line(img, (p_fl[0], p_fl[1]), (p_fr[0], p_fr[1]), (0, 0, 255), thickness=2)
    cv2.line(img, (p_fr[0], p_fr[1]), (p_rr[0], p_rr[1]), (0, 0, 255), thickness=2)
    cv2.line(img, (p_rr[0], p_rr[1]), (p_rl[0], p_rl[1]), (0, 0, 255), thickness=2)
    cv2.line(img, (p_rl[0], p_rl[1]), (p_fl[0], p_fl[1]), (0, 0, 255), thickness=2)

    #################### get trajectory and extract image sections ####################

    XY_traj = Traj1(-0.00, 0, 10, 1.6, 1.5, 0, 0, 0, 1, 1.717)
    Xs_traj1 = np.array(XY_traj[0]) - 1.6   # original point for image-vehicle conversion is on center of front axle
    Xs_traj2 = np.array(XY_traj[2]) - 1.6
    Ys_traj1 = np.array(XY_traj[1])
    Ys_traj2 = np.array(XY_traj[3])
    distl = np.array(XY_traj[4])
    distr = np.array(XY_traj[5])

    xs_traj1 = ((ymax - Ys_traj1) / y_step).astype(np.int16)
    xs_traj2 = ((ymax - Ys_traj2) / y_step).astype(np.int16)
    ys_traj1 = ((xmax - Xs_traj1) / x_step).astype(np.int16)
    ys_traj2 = ((xmax - Xs_traj2) / x_step).astype(np.int16)

    num_sec = 8
    w_sec = h/num_sec
    W_sec = (xmax-xmin)/num_sec

    [img_sec1, xs_bv_sec1, ys_bv_sec1, Xs_bv_sec1, Ys_bv_sec1, d_bv_sec1] = ImgSecExtract(img_bv, xmin, xmax, ymin, ymax, w, h, x_step, y_step, Xs_traj1, Ys_traj1, num_sec, distl)
    [img_sec2, xs_bv_sec2, ys_bv_sec2, Xs_bv_sec2, Ys_bv_sec2, d_bv_sec2] = ImgSecExtract(img_bv, xmin, xmax, ymin, ymax, w, h, x_step, y_step, Xs_traj2, Ys_traj2, num_sec, distr)
    img_sec = np.concatenate((img_sec1, img_sec2), axis=3).astype(np.uint8)

    img_bv_draw = img_bv   # use only for visualization
    for i in range(len(xs_traj1)-1):
        cv2.line(img_bv_draw, (xs_traj1[i], ys_traj1[i]), (xs_traj1[i+1], ys_traj1[i+1]), (0, 0, 255), thickness=2)

    for i in range(len(xs_traj2) - 1):
        cv2.line(img_bv_draw, (xs_traj2[i], ys_traj2[i]), (xs_traj2[i + 1], ys_traj2[i + 1]), (0, 0, 255), thickness=2)

    for i in range(img_sec1.shape[3]):
        cv2.rectangle(img_bv_draw, (int(xs_bv_sec1[i]-w_sec/2), int(ys_bv_sec1[i]-w_sec/2)),
                      (int(xs_bv_sec1[i]+w_sec/2), int(ys_bv_sec1[i]+w_sec/2)), (0, 255, 0))
    for i in range(img_sec2.shape[3]):
        cv2.rectangle(img_bv_draw, (int(xs_bv_sec2[i] - w_sec / 2), int(ys_bv_sec2[i] - w_sec / 2)),
                      (int(xs_bv_sec2[i] + w_sec / 2), int(ys_bv_sec2[i] + w_sec / 2)), (0, 255, 0))

    cv2.imshow('img_bv', img_bv_draw)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

