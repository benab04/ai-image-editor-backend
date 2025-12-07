"""
API Router for Edit endpoint
"""
import traceback
from typing import Optional

from fastapi import APIRouter, HTTPException, Header

from app.models.edit import (
    EditRequest,
    EditResponse
)
from app.services.edit_service import EditService
from fastapi import APIRouter, UploadFile, File, Form, Header, HTTPException
from typing import Optional
import base64
import traceback

router = APIRouter(
    prefix="/api/v1",
    tags=["Edit"],
    responses={404: {"description": "Not found"}},
)
@router.post("/edit")
async def edit_image(
    prompt: str = Form(...),
    # original_image: UploadFile = File(...),
    mask_image: UploadFile = File(...),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Edit an image using AI and return segmented layers.

    POST /api/v1/edit
    Content-Type: multipart/form-data
    """
    try:
        print("\n" + "="*50)
        print("🎨 Edit Request Received (Multipart)")
        print("="*50)
        print(f"📝 Prompt: {prompt}")
        # print(f"📁 Original Filename: {original_image.filename}")

        # 1. Read the raw bytes from the uploaded files
        # original_bytes = await original_image.read()
        mask_bytes = await mask_image.read()

        # ---------------------------------------------------------
        # OPTION A: If EditService expects Base64 strings
        # (Use this if you don't want to rewrite your Service logic)
        # ---------------------------------------------------------
        # original_b64 = base64.b64encode(original_bytes).decode("utf-8")
        mask_b64 = base64.b64encode(mask_bytes).decode("utf-8")

        result = await EditService.edit_and_segment(
            # original_image=original_b64,
            mask_image=mask_b64,
            prompt=prompt
        )
        import os
        # save_dir = "output_results"
        # os.makedirs(save_dir, exist_ok=True)  # Creates folder if it doesn't exist

        # 2. Extract the base64 string
        # b64_string = result.get("edited_image")

        # if b64_string:
        #     # Remove header if present (e.g., "data:image/png;base64,...")
        #     if "," in b64_string:
        #         b64_string = b64_string.split(",")[1]

        #     # 3. Decode bytes
        #     image_bytes = base64.b64decode(b64_string)

        #     # 4. Create a unique filename
        #     # timestamp = int(time.time())
        #     filename = f"edited_result.png"
        #     file_path = os.path.join(save_dir, filename)

        #     # 5. Write to disk
        #     with open(file_path, "wb") as f:
        #         f.write(image_bytes)

        #     print(f"✅ Saved edited image to: {file_path}")
        # else:
        #     print("❌ No edited_image found in result.")

        # ---------------------------------------------------------
        # OPTION B: If EditService can accept raw bytes
        # (Cleaner, saves an encoding/decoding step)
        # ---------------------------------------------------------
        # result = await EditService.edit_and_segment(
        #     original_image=original_bytes,
        #     mask_image=mask_bytes,
        #     prompt=prompt
        # )

        # print(f"✅ Edit Complete! {len(result['new_layers'])} new layers extracted.")

        return result

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Internal server error: {str(e)}")
    
@router.post("/compose")
async def compose_image(
    # prompt: str = Form(...),
    # original_image: UploadFile = File(...),
    image: UploadFile = File(...),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Edit an image using AI and return segmented layers.

    POST /api/v1/compose
    Content-Type: multipart/form-data
    """
    try:
        print("\n" + "="*50)


        image_bytes = await image.read()

        image_b64 = base64.b64encode(image_bytes).decode("utf-8")


        prompt=""
        import os
        if image_b64:
            b64_string = image_b64
            # Remove header if present (e.g., "data:image/png;base64,...")
            if "," in b64_string:
                b64_string = b64_string.split(",")[1]

            # 3. Decode bytes
            image_bytes = base64.b64decode(b64_string)

            # 4. Create a unique filename
            # timestamp = int(time.time())
            save_dir = "output"
            filename = f"whitebg_result.png"
            os.makedirs(save_dir,exist_ok=True)
            file_path = os.path.join(save_dir, filename)

            # 5. Write to disk
            with open(file_path, "wb") as f:
                f.write(image_bytes)

            print(f"✅ Saved edited image to: {file_path}")
        else:
            print("❌ No edited_image found in result.")
        result = await EditService.compose_image(
            image_base64=image_b64,
            prompt=prompt)


        # print(f"📝 Prompt: {prompt}")
        # print(f"📁 Original Filename: {original_image.filename}")

        # 1. Read the raw bytes from the uploaded files
        # original_bytes = await original_image.read()
        # mask_bytes = await mask_image.read()

        # ---------------------------------------------------------
        # OPTION A: If EditService expects Base64 strings
        # (Use this if you don't want to rewrite your Service logic)
        # ---------------------------------------------------------
        # original_b64 = base64.b64encode(original_bytes).decode("utf-8")
        # mask_b64 = base64.b64encode(mask_bytes).decode("utf-8")

        # result = await EditService.edit_and_segment(
        #     # original_image=original_b64,
        #     mask_image=mask_b64,
        #     prompt=prompt
        # )
        # import os
        # save_dir = "output_results"
        # os.makedirs(save_dir, exist_ok=True)  # Creates folder if it doesn't exist

        # 2. Extract the base64 string
        # b64_string = result.get("edited_image")

        # if b64_string:
        #     # Remove header if present (e.g., "data:image/png;base64,...")
        #     if "," in b64_string:
        #         b64_string = b64_string.split(",")[1]

        #     # 3. Decode bytes
        #     image_bytes = base64.b64decode(b64_string)

        #     # 4. Create a unique filename
        #     # timestamp = int(time.time())
        #     filename = f"edited_result.png"
        #     file_path = os.path.join(save_dir, filename)

        #     # 5. Write to disk
        #     with open(file_path, "wb") as f:
        #         f.write(image_bytes)

        #     print(f"✅ Saved edited image to: {file_path}")
        # else:
        #     print("❌ No edited_image found in result.")

        # ---------------------------------------------------------
        # OPTION B: If EditService can accept raw bytes
        # (Cleaner, saves an encoding/decoding step)
        # ---------------------------------------------------------
        # result = await EditService.edit_and_segment(
        #     original_image=original_bytes,
        #     mask_image=mask_bytes,
        #     prompt=prompt
        # )

        # print(f"✅ Edit Complete! {len(result['new_layers'])} new layers extracted.")

        return result

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Internal server error: {str(e)}")
    

    
