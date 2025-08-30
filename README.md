
# Redactify - an AI, privacy-centric assistant
Redactify is a cross-platform mobile application that aims to protect users' privacy in the materials posted online by performing redaction on areas of images/videos that potentially contain sensitive information such as Personal Identifiable Information (PII). Powered by Computer Vision Deep Learning models, it aims to position itself as as protective layer for TikTok users to filter out sensitive information before uploading a post onto the platform, keeping users safe from potential data leakages and threats revolving their PII. This application is also deeply integrated with TikTok, allow users to share their privacy enhanced video onto the platform conveniently.

**Personal Identifiable Information (PII) is any data that can be used to identify a specific person, either directly or indirectly

## Problem Statement
This project was done as part of TechJam 2025, following the track: *7. Privacy Meets AI: Building a Safer Digital Future* (AI for Privacy).

As user-generated content on social media continues to grow, so does the risk of unintentionally sharing personally identifiable information (PII) such as faces, IDs, card details in images and videos. Once posted, this sensitive data can be exploited for identity theft, stalking, or other malicious activities, leading to privacy violations, reputational damage, and potential legal consequences. Manual review of content is time-consuming, prone to human error, and unscalable—especially for platforms processing millions of uploads daily.

## Features
- Option to capture image/video from phone camera or upload existing media from phone gallery.
- Flexiblity of choosing the type of PII to filter before sending image/video for processing.
- Output image/video is blurred, protecting the user from leaking their sensitive information online. 
- Filters out PII including, but not limited to, faces, bar codes, credit cards, passwords, emails and zipcodes. 
- Allows users to share redacted video directly onto TikTok.

## Examples
The following examples show the kinds of sensitive PII that are redacted from the user's input images:
![redacted_images](redaction.png)

## User Flow
1. In the app's homepage, user chooses between (a) upload and (b) capture.
2. User performs the uploading/capturing of the image/video.
3. User reviews image/video.
4. User chooses types of sensitive information to redact from image/video by selecting from the dropdown menu.
5. User confirms decision and presses the button to send.
6. After a short moment, the resulting redacted image/video is rendered onto the screen, allowing the user to save the redacted image/video to their phone storage.
7. User can share the redacted video directly onto TikTok.

![app_image](app.png)

## Architecture
![architecture_image](architecture.png)

## Tech Stack
- Frontend: React Native with Expo
- Backend: FastAPI
- ML: OpenCV, HuggingFace
- Libraries: [PP-OCR](https://github.com/PaddlePaddle/Paddle) (Text Detection & Text Recognition), [YOLOv11](https://docs.ultralytics.com/models/yolo11/) (Face, Bar Code, Credit Card detection)
- Cloud: AWS

## Machine Learning Pipeline 

Inference Stage:

We run 2 models in parallel, one for object-based PII like faces, barcodes and credit cards, and another for text-based PII, such as address, emails, phone number. The object based pipeline uses a multiclass detection variant of a YOLOv11 model to detect. The text based pipeline uses PaddlePaddle OCR to detect text locations, parse them into words. We then run the text through a finetuned LLM model to detect chunks of text which are deemed as PII. Finally, we add gaussian noise to them using the bounding box coordinates. We used PaddlePaddle OCR out of the box as it was a sufficient solution for our Proof of Concept. While we also explored CRAFT for text detection, we ultimately did not use it in our final pipeline as PaddlePaddle OCR came with its own text detection pipeline that was much more efficient and accurate.

Training:

All models were trained with supervised fine tuning. The YOLO model was trained with a dataset of ~3000 images with labelled bounding boxes of the various relevant objects in the photo. For semantic PII text detection, we explored distilbert and DeBERTaV3. For distilbert, we gathered a custom dataset with the label of the specific PII present in the text. For DeBERTaV3, the model was trained using masked privacy tokens, predicting probabilities of various start and end positions for various labelled PII words. We ultimately decided on DeBERTaV3 due to its ability to segment out the NER positions and labels with relatively high accuracy, likely due to its novel disentangled attention and enhanced masked decoding.

## Two ways to run our server
- Using our cloud server:
1) You are good to go!


- Setting up our code (`text_recognition_module/deployment`) on your local server:
1) Create a Ngrok account and set up ngrok authentication token using the command ```./ngrok authtoken <token>``` (token is from your ngrok account) (instructions can be found here https://www.sitepoint.com/use-ngrok-test-local-site/).
2) install the dependencies from the text-recognition-from-image/deployment folder into a virtual environment ```pip install -r requirements.txt```.
3) Activate the virtual environment and open up the text-recognition-from-image/deployment folder.
4) Run ```python -m uvicorn main:app --reload --port 8000``` to start the server.
5) Run ```ngrok http 8000``` to enable remote access to the server.
6) change the environment variable under `frontend`, ```EXPO_PUBLIC_API_URL``` to the .ngrok-free.app link generated by ngrok.
