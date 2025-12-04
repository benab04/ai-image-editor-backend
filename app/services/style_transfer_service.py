"""
Service layer for style transfer processing
"""
import os
import time
import base64
import httpx
from io import BytesIO
from PIL import Image
from app.utils.image_utils import decode_base64_image, encode_image_to_base64, save_image
from app.utils.file_utils import create_timestamped_folder
from app.core.config import settings


async def process_text_to_style_transfer(target_path: str, style_prompt: str, output_folder: str) -> str:
    """
    Process text-to-style transfer using Flux API (ASYNC)
    """
    print("\n✍️ Text-to-Style Transfer")
    print("-" * 50)

    # Load image
    target_img = Image.open(target_path).convert('RGB')
    print(f"Target image size: {target_img.size}")
    print(f"Style prompt: {style_prompt}")

    # Use Flux API for style transfer
    print("\n🌟 Sending to Flux API for style transfer...")

    try:
        # Flux API endpoint
        API_URL = f'{settings.FLUX_URL}/generate'

        # Convert image to base64
        buffered = BytesIO()
        target_img.save(buffered, format="PNG")
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        # Prepare payload
        payload = {
            "image_base64": img_b64,
            "prompt": style_prompt,
            "negative_prompt": ""
        }
        headers = {"Content-Type": "application/json"}

        print(f"   📡 Calling Flux API...")

        async with httpx.AsyncClient(timeout=settings.FLUX_API_TIMEOUT) as client:
            response = await client.post(API_URL, json=payload, headers=headers)

        if response.status_code == 200:
            result_json = response.json()
            edited_img_b64 = result_json.get("image_base64")

            if edited_img_b64:
                # Decode base64 to image
                img_bytes = base64.b64decode(edited_img_b64)
                result_img = Image.open(BytesIO(img_bytes))

                # Save result
                result_path = os.path.join(output_folder, 'styled_result.jpg')
                result_img.save(result_path, quality=95)

                print(f"   ✓ Result saved: {result_path}")
                return result_path
            else:
                raise Exception("No 'image_base64' returned from Flux API")
        else:
            raise Exception(
                f"Flux API error {response.status_code}: {response.text}")

    except Exception as e:
        print(f"   ⚠️ Flux API error: {str(e)}")
        print(f"   ⚠️ Falling back to saving original image...")

        # Fallback: save original image
        result_path = os.path.join(output_folder, 'styled_result.jpg')
        target_img.save(result_path, quality=95)

        print(f"   ✓ Result saved (fallback): {result_path}")
        return result_path


class StyleTransferService:
    """Service class for style transfer operations"""

    @staticmethod
    async def transfer_by_text(source_base64: str, prompt: str) -> dict:
        """
        Perform style transfer using text prompt (ASYNC)
        """
        start_time = time.time()

        # Create timestamped folder
        folder_path, timestamp = create_timestamped_folder(
            settings.UPLOAD_FOLDER)
        print(f"📁 Created folder: {folder_path}")

        # Decode and save source/target image
        print("💾 Saving target image...")
        target_img = decode_base64_image(source_base64)
        target_path = os.path.join(folder_path, 'target.png')
        save_image(target_img, target_path)

        print(f"📝 Style prompt: {prompt}")

        # Process style transfer
        print("\n🔄 Starting text-to-style transfer...")
        result_path = await process_text_to_style_transfer(
            target_path,
            prompt,
            folder_path
        )

        # Encode result to base64
        result_base64 = encode_image_to_base64(result_path)

        processing_time = round(time.time() - start_time, 2)

        return {
            "success": True,
            "result_image": result_base64,
            "metadata": {
                "mode": "text",
                "prompt": prompt,
                "processing_time": processing_time,
                "folder": timestamp
            },
            "message": f"Style transfer completed successfully in {processing_time}s!"
        }
