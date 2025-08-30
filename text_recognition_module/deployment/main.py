from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Form
from fastapi.responses import StreamingResponse
from blur import blur_sensitive_regions_in_image, blur_sensitive_regions_in_video
import tempfile
import mimetypes
import shutil
import os

app = FastAPI()

@app.post("/blur")
async def blur_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...), 
    filters: str = Form("")
):
    filter_list = [f.strip().lower() for f in filters.split(",") if f.strip()]
    mime_type, _ = mimetypes.guess_type(file.filename)
    if mime_type is None:
        raise HTTPException(status_code=400, detail="Could not determine file type")

    _, ext = os.path.splitext(file.filename)
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_input:
        shutil.copyfileobj(file.file, temp_input)
        temp_input_path = temp_input.name

    try:
        if mime_type.startswith("image"):
            output_path = blur_sensitive_regions_in_image(temp_input_path, filter_list)
            media_type = "image/png"
        elif mime_type.startswith("video"):
            output_path = blur_sensitive_regions_in_video(temp_input_path, filter_list)
            media_type = "video/mp4"
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {mime_type}")

        # Open the output file BEFORE scheduling its deletion
        file_stream = open(output_path, "rb")

        # Schedule both input and output files for cleanup AFTER response is done
        background_tasks.add_task(file_stream.close)
        background_tasks.add_task(os.remove, temp_input_path)
        background_tasks.add_task(os.remove, output_path)

        return StreamingResponse(file_stream, media_type=media_type)

    except Exception as e:
        #os.remove(temp_input_path)
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
