import sys

import numpy as np
import cv2 as cv

def main():
    if len(sys.argv) != 2:
        print('Error: please provide filepath to item to display')
        return 1

    data = np.load(sys.argv[1])
    print(data.shape)
    print(np.max(np.abs(data[:, :, 0] - data[:, :, 1])))
    cv.imshow('EGAD', data)
    cv.waitKey()

if __name__ == '__main__':
    main()
