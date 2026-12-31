"""
Steps
    Get image frame
    (Optional) undistort image
    Filter lane color using hsv inRange
    Get ROI
    Warp image
    Get lane polynomial and coordinates

"""

import numpy as np
import cv2 as cv

import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt  # Used for plotting and error checking


class SimpleLaneDetector(object):
    """docstring for ClassName"""

    def __init__(self, ):
        """Constructor for SimpleLaneDetector:
        Steps:
            blur
            hsv
            threshold
            morphology
            get contours
            get coordinates
            separate right and left lanes
        """
        self.frame = None

    def blur_image(self, frame, kernel=(5, 5)):
        # Remove noise from the image
        blurred_image = cv.GaussianBlur(frame, kernel, 0)
        return blurred_image

    def convert_color_space(self, frame):
        # convert to HSV color space. switch to HSV color format to lift blues from image
        hsv_image = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        return hsv_image

    def threshold_image(self, frame, lower_bound=(100, 50, 50), upper_bound=(150, 255, 255)):
        """Simple case: blue pixels."""
        # blue color mask
        mask = cv.inRange(frame, lower_bound, upper_bound)
        return mask

    def get_morphological_tranformation(self, frame, kernel=np.ones((5, 5), np.uint8)):
        eroded_image = cv.erode(frame, kernel, iterations=1)
        return eroded_image

    def get_contours(self, frame):
        contours, hierarchy = cv.findContours(frame, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
        return contours, hierarchy

    def get_lane_pixel_coordinates(self, frame):
        # get the pixels from the mask
        pixel_coordinates = np.argwhere(frame)
        # flip the row and column for easy indexing as column, row (x, y) instead of row, column
        pixel_coordinates[:, [1, 0]] = pixel_coordinates[:, [0, 1]]
        return pixel_coordinates

    def detect_lanes(self, frame, threshold=None):
        # todo: implement CUDA version
        if threshold is None:
            threshold = {'low': (100, 50, 50), 'high': (150, 255, 255)}

        blurred_image = self.blur_image(frame)
        hsv_image = self.convert_color_space(blurred_image)
        mask = self.threshold_image(hsv_image, lower_bound=threshold.get('low'), upper_bound=threshold.get('high'))
        eroded_image = self.get_morphological_tranformation(mask)

        # get blobs from mask
        contours, hierarchy = self.get_contours(eroded_image)
        contour_canvas = np.zeros_like(eroded_image)
        # optionally plot contours
        cv.drawContours(contour_canvas, contours, -1, 255, 1)

        # get pixel coordinates
        pixel_coordinates = self.get_lane_pixel_coordinates(contour_canvas)
        return pixel_coordinates, contour_canvas


