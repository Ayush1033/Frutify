# Fruit Quality Detector Prototype - Project Proposal

## 1. Overview
This project is a simple web-based prototype for detecting fruit quality using image analysis. It takes a photo of a fruit and classifies it as "good" or "bad" based on visual cues like dark spots, brown areas, and large blemishes. The system uses basic rules instead of machine learning, making it easy to understand and run.

## 2. Problem Statement
Farmers and stores need a quick way to check fruit quality without experts. Manual inspection is slow and subjective. This tool automates the process using a computer to analyze images, helping reduce waste and improve quality control.

## 3. Solution
- **Web App:** A simple website where users upload fruit photos.
- **Analysis:** The app looks for dark (bruised), brown (rotting), and large spot areas in the image.
- **Output:** Returns "good" or "bad" with scores showing how much of each problem was found.
- **Technology:** Built with Python, Flask (web server), OpenCV (image processing), and PIL (image handling).

## 4. How It Works (Technical Details)
- **Image Upload:** User selects a photo on the website.
- **Processing Steps:**
  1. Convert image to HSV color space.
  2. Find dark pixels (brightness < 90).
  3. Find brown pixels (hue 5-30, saturation >40, brightness 40-220).
  4. Clean up noise with morphology (remove small dots).
  5. Find large spots (areas >0.1% of image).
  6. Calculate ratios: dark_ratio, brown_ratio, large_spot_ratio.
  7. Score = min(1.0, dark_ratio*2 + brown_ratio*1.5 + large_spot_ratio*5).
  8. If score > 0.05, label = "bad"; else "good".
- **Output:** JSON with label, score, and ratios.

## 5. Benefits
- **Fast:** Processes images in seconds.
- **Simple:** No complex AI needed, easy to change rules.
- **Accessible:** Web-based, works on any device with a browser.
- **Cost-Effective:** Uses free tools, runs on a basic computer.

## 6. Limitations and Future Improvements
- **Current Limits:** Rules are fixed, may not work for all fruits or lighting. Prototype only.
- **Improvements:**
  - Train a real AI model (CNN) for better accuracy.
  - Add more fruits (apples, bananas, etc.).
  - Improve UI with drag-and-drop and batch processing.
  - Add training data collection and model retraining.
  - Deploy to cloud for online use.

## 7. Requirements
- **Hardware:** Computer with camera or image files.
- **Software:** Python 3, Flask, OpenCV, PIL.
- **Setup:** Install dependencies from requirements.txt, run `python app.py`.

## 8. Timeline
- **Week 1:** Finish prototype and testing.
- **Week 2:** Add improvements and documentation.
- **Ongoing:** Collect feedback and iterate.

## 9. Conclusion
This prototype shows how simple image analysis can help with fruit quality. It's a starting point for a full AI system. With more data and training, it can become very accurate.