# Geometric Sync Recovery

A small research project with several Python solutions for **geometric synchronization recovery** and **perspective rectification** of rectangular objects in images and videos.

The project focuses on recovering the geometry of:
- phone screens,
- laptop and monitor screens,
- paper documents,
- receipts and other rectangular objects captured at an angle.

At the current stage, the repository contains **three photo-based solutions** and **one video-based solution**. The three photo solutions have already been tested on images from `full_dataset/test/images`, while the video solution is implemented but **has not been tested yet**. The next step is to **compare the solutions** in terms of detection quality, stability, and final rectification results.

---

## Repository Structure

### `screen_crop_basic.py`
The simplest baseline solution for photos. It converts the image to grayscale, applies blur and edge detection, finds the largest external contour, approximates it with a rotated rectangle, and rectifies the selected area with a perspective transform. It also saves comparison images with the original input and the rectified result. This solution is already tested on the photo dataset. 

### `screen_segmentation_photo.py`
A stronger contour-based solution for photos. Instead of relying only on the largest contour, it generates multiple quadrilateral candidates from contours, scores them by area, rectangularity, convexity, brightness, and edge density, and then selects the best candidate before applying rectification. This solution is also already tested on the photo dataset. 

### `line_based_screen_rectification.py`
A hybrid photo solution that combines **line-based** and **contour-based** candidate generation. It detects straight line segments, builds quadrilateral candidates from both lines and contours, removes duplicates, scores all candidates, and selects the best one. For paper-like objects, it can additionally apply a soft dewarping step after rectification. This is currently the most advanced photo solution in the repository, and it has also been tested on the dataset.

### `screen_segmentation_video_fixed_quad.py`
A separate solution for videos. It samples the beginning of the video, estimates a robust fixed quadrilateral, checks whether the scene is stable, and then rectifies the full video either in **static mode** or **dynamic mode**. This file is intended for video processing only. The implementation is present, but it has not been tested yet. 

---

## Implemented Solutions

### 1. Basic contour baseline
A straightforward approach based on:
- grayscale conversion,
- Gaussian blur,
- Canny edges,
- morphological closing,
- largest contour selection,
- `minAreaRect`,
- perspective transform.

This solution is fast and simple, but it is also the most fragile one when the background is complex or when the largest contour is not the actual target object.

### 2. Scored contour-based rectification
A more robust contour pipeline that:
- builds several quadrilateral candidates,
- evaluates them with a handcrafted scoring function,
- selects the best candidate,
- applies rectification.

Compared to the baseline, this method is more stable and less dependent on a single contour.

### 3. Hybrid line + contour rectification
A more universal solution that:
- detects line segments,
- generates candidates from both lines and contours,
- scores them jointly,
- rectifies the best candidate,
- optionally applies soft dewarping for paper-like objects.

This method is designed to handle a wider range of inputs, including screens and paper documents.

### 4. Fixed-quad video rectification
A video-oriented solution that:
- probes the first part of the video,
- estimates a robust fixed quadrilateral,
- decides between static and dynamic processing,
- rectifies video frames accordingly.

This solution is currently included as an implementation draft and will be evaluated later. 
