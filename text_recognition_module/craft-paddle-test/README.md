# TechJam hackathon text recognition module

## Installation
```bash
python -m pip install -r requirements2.txt
```
## Usage
Running the baseline CRAFT text detection code:
```bash
python test.py 
```

Running CRAFT + wonky PaddleOCR module:
```bash
python craft_paddle_ocr.py --gpu
```

Running CRAFT + solid text recognition module:
```bash
python craft_paddle_text_recognition.py --gpu
```

Running CRAFT + much more complex but still buggy pipeline
```bash
python run_ocr_pipeline.py --gpu
```

For each of these options, there are arguments that can be set, such as the input path to test images and the output path to results, and other options.
