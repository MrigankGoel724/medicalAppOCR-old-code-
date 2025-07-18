import os
import dropbox
from dotenv import load_dotenv
from PIL import Image
from io import BytesIO
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch

# Load .env file
load_dotenv()

# Dropbox access token
ACCESS_TOKEN = os.getenv("API_Dropbox")
dbx = dropbox.Dropbox(ACCESS_TOKEN)

# Load TrOCR processor and model
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
model.eval()

# Folder path in Dropbox
folder_path = "/originalPrescriptions"

# List first 5 files in the Dropbox folder
try:
    result = dbx.files_list_folder(folder_path)
    all_files = [entry.name for entry in result.entries if isinstance(entry, dropbox.files.FileMetadata)]
    first_five_files = all_files[:5]
except Exception as e:
    print(f"Error listing folder: {e}")
    first_five_files = []

# Process each of the first five files
for file_name in first_five_files:
    print(f"\nProcessing: {file_name}")
    try:
        # Download image file from Dropbox
        _, response = dbx.files_download(f"{folder_path}/{file_name}")
        image = Image.open(BytesIO(response.content)).convert("RGB")

        # Run through TrOCR
        pixel_values = processor(images=image, return_tensors="pt").pixel_values
        with torch.no_grad():
            generated_ids = model.generate(pixel_values)

        # Decode and print result
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        print("\n=== OCR TEXT ===\n")
        print(text)

    except Exception as e:
        print(f"Error processing {file_name}: {e}")
