"""
Service for Edit functionality
"""
import os
import httpx  # CHANGED: Replaced requests with httpx
from typing import Dict, Any, List
from dotenv import load_dotenv
import base64

# Import the segment_everything service to reuse its logic
from app.services.segment_everything_service import SegmentEverythingService

load_dotenv()

FLUX_URL =  f'{os.getenv("FLUX_URL")}/generate'
FLUX_FILL_URL = f'{os.getenv("FLUX_FILL_URL")}/edit'


class EditService:
    """
    Service class for image editing with AI.
    Combines Flux editing with automatic segmentation.
    """
    
    @staticmethod
    # CHANGED: Added 'async'
    async def call_flux_api(
        prompt: str,
        original_image: str,
        mask_image: str,
        num_inference_steps: int = 10,
        guidance_scale: float = 4.5,
        seed: int = 42
    ) -> str:
        """
        Call Flux API for image editing (ASYNC).
        
        Args:
            prompt: Edit instruction
            original_image: Base64 encoded original image
            mask_image: Base64 encoded mask image
            num_inference_steps: Number of inference steps
            guidance_scale: Guidance scale for generation
            seed: Random seed
            
        Returns:
            Base64 encoded edited image
        """

        # print(original_image)
        mask_image_ = mask_image.split(",")[1]
        PREPEND_PROMPT = "only make changes in the image 1 region corresponding to the white region in image 2"

        payload = {
            "prompt": prompt,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "mask": mask_image_,
            "image": original_image
        }
        
        # CHANGED: async with httpx
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                # FLUX_URL,
                FLUX_FILL_URL,
                json=payload,
                headers={'Content-Type': 'application/json'}
            )
        
            if response.status_code != 200:
                raise Exception(f"Flux API error: {response.text}")
            
            return response.json()["image"]
    

    @staticmethod
    # CHANGED: Added 'async'
    async def call_normal_flux_api(
        prompt: str,
        # original_image: str,
        mask_image: str,
        num_inference_steps: int = 10,
        guidance_scale: float = 4,
        seed: int = 42
    ) -> str:
        """
        Call Flux API for image editing (ASYNC).
        
        Args:
            prompt: Edit instruction
            original_image: Base64 encoded original image
            mask_image: Base64 encoded mask image
            num_inference_steps: Number of inference steps
            guidance_scale: Guidance scale for generation
            seed: Random seed
            
        Returns:
            Base64 encoded edited image
        """
        import cv2
        import numpy as np
        from PIL import Image
        # print(original_image)
        # mask_image_ = mask_image.split(",")[1]
        mask_image_ = mask_image

        PREPEND_PROMPT = "Only make changes to the object in the image and do not change anything in the white layer. Keep the orientation and object as it is"
        image_bytes = base64.b64decode(mask_image_)
        nparr = np.frombuffer(image_bytes, np.uint8)

        # 3. Decode the buffer into a formatted image (H, W, C)
        # IMREAD_UNCHANGED ensures you keep the Alpha channel (transparency) if present
        final_mask = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)

        bgr_only = final_mask[:, :, :3]
        chosen_layer = final_mask


        alpha = chosen_layer[:, :, 3]
        obj_mask = alpha > 0

        # Create white background (BGR)
        white_bg = np.full(bgr_only.shape, 255, dtype=np.uint8)  # BGR
        white_bg[obj_mask] = bgr_only[obj_mask]  # keep object from original BGR

        # Convert BGR → RGB PIL for Flux
        white_rgb = cv2.cvtColor(white_bg, cv2.COLOR_BGR2RGB)
        # white_pil = Image.fromarray(white_rgb)

        # white_bgr = cv2.cvtColor(white_rgb, cv2.COLOR_RGB2BGR)
        # cv2.imwrite(f"debug_white_bg.png", white_rgb)

        retval, buffer = cv2.imencode('.png', white_rgb)

        # Convert to base64 string
        img_str = base64.b64encode(buffer).decode('utf-8')

        # import os
        # save_dir = "output_results"
        # os.makedirs(save_dir, exist_ok=True)  # Creates folder if it doesn't exist

        # 2. Extract the base64 string
        b64_string = img_str

        if b64_string:
            # Remove header if present (e.g., "data:image/png;base64,...")
            if "," in b64_string:
                b64_string = b64_string.split(",")[1]

            # 3. Decode bytes
            image_bytes = base64.b64decode(b64_string)

            # 4. Create a unique filename
            # timestamp = int(time.time())
            # filename = f"whitebg_result.png"
            # file_path = os.path.join(save_dir, filename)

            # 5. Write to disk
        #     with open(file_path, "wb") as f:
        #         f.write(image_bytes)

        #     print(f"✅ Saved edited image to: {file_path}")
        # else:
        #     print("❌ No edited_image found in result.")
        payload = {
            "prompt": f'{prompt}',
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "images_base64": [img_str],
            # "image": original_image
        }
        # print(payload)
        # CHANGED: async with httpx
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                FLUX_URL,
                # FLUX_FILL_URL,
                json=payload,
                headers={'Content-Type': 'application/json'}
            )
            # print(response)
            if response.status_code != 200:
                raise Exception(f"Flux API error: {response.text}")
            
            return response.json()["image"]

    @staticmethod
    # CHANGED: Added 'async'
    async def edit_and_segment(
        # original_image: str,
        mask_image: str,
        prompt: str
    ) -> Dict[str, Any]:
        """
        Main pipeline: Edit image with Flux, then segment all objects.
        
        Flow:
        1. Call Flux API to edit the image
        2. Pass edited image through segment-everything pipeline
        3. Return edited image + new layers
        
        Args:
            original_image: Base64 encoded original image
            mask_image: Base64 encoded mask image
            prompt: Edit instruction
            
        Returns:
            Dictionary with edited_image and new_layers
        """
        print("Step 1: Calling Flux API for image editing...")
        print(f"  Prompt: {prompt}")
        
        # Call Flux to edit the image
        # CHANGED: Added 'await'

        

        edited_image = await EditService.call_normal_flux_api(
            prompt=prompt,
            # original_image=original_image,
            mask_image=mask_image
        )

        # if edited_image.startswith("data:image"):
        #     edited_image = edited_image.split(",")[1]
        import numpy as np
        import io
        from PIL import Image
        
        image_bytes = base64.b64decode(edited_image)
        # 1. Use io.BytesIO to treat the raw bytes as a file
        image_stream = io.BytesIO(image_bytes)
        # 2. Use PIL to open and decode the image (e.g., PNG/JPEG)
        pil_image = Image.open(image_stream)
        # 3. Convert the PIL Image object to a NumPy array
        numpy_array = np.array(pil_image)

        from rembg import remove

        final_image=remove(numpy_array)

        pil_image = Image.fromarray(final_image)

        # 2. Use io.BytesIO to save the PIL Image into a memory buffer as PNG bytes
        byte_arr = io.BytesIO()
        pil_image.save(byte_arr, format='PNG')
        image_bytes = byte_arr.getvalue()

        base64_encoded_image = base64.b64encode(image_bytes).decode('utf-8')

        # print("✅ Image editing complete!")
        
        # # Step 2: Segment the edited image
        # print("Step 2: Segmenting edited image...")


        
        # # CHANGED: Added 'await' (Since we updated SegmentEverythingService to be async)
        # segmentation_result = await SegmentEverythingService.segment_everything(image_bytes)
        
        # print(f"✅ Segmentation complete! {segmentation_result['total_layers']} layers extracted.")
        
        # Return combined result
        return {
            "success": True,
            "edited_image": base64_encoded_image,
            # "new_layers": segmentation_result["layers"],
            "message": "Edit complete"
        }
    

    @staticmethod
    # CHANGED: Added 'async'
    async def call_flux_final_api(
        # original_image: str,
        edited_image: str,
        prompt: str,
        num_inference_steps: int = 10,
        guidance_scale: float = 4,
        seed: int = 42
    ) -> str:
        
        # edited_image_ = edited_image.split(",")[1]
        PREPEND_PROMPT = "Complete the image with generative fill wherever there are black spots"

        payload = {
            "prompt": PREPEND_PROMPT,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "images_base64": [edited_image]
        }
        
        # CHANGED: async with httpx
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                # FLUX_URL,
                FLUX_URL,
                json=payload,
                headers={'Content-Type': 'application/json'}
            )
        
            if response.status_code != 200:
                raise Exception(f"Flux API error: {response.text}")
            
            return response.json()["image"]
        

        
    
    @staticmethod
    # CHANGED: Added 'async'
    async def compose_image(
        # original_image: str,
        image: str,
        prompt:str
    ) -> Dict[str, Any]:
        
        print("Step 1: Calling Flux API for image editing...")
        
        # Call Flux to edit the image
        # CHANGED: Added 'await'
        # image_bytes = base64.b64decode(image)

        # output_dir = "output"
        # filename = "input.jpg"
        # file_path = os.path.join(output_dir, filename)

        # # 3. Create the directory if it doesn't exist
        # os.makedirs(output_dir, exist_ok=True)

        # # 4. Write the bytes to a file
        # with open(file_path, "wb") as f:
        #     f.write(image_bytes)

        # print(f"Image saved to: {file_path}")
        
        edited_image = await EditService.call_flux_final_api(
            edited_image=image,
            prompt=prompt,
            # original_image=original_image,
            
        )

        # if edited_image.startswith("data:image"):
        #     edited_image = edited_image.split(",")[1]

        
        # print("✅ Image editing complete!")
        
        # # Step 2: Segment the edited image
        # print("Step 2: Segmenting edited image...")


        
        # # CHANGED: Added 'await' (Since we updated SegmentEverythingService to be async)
        # segmentation_result = await SegmentEverythingService.segment_everything(image_bytes)
        
        # print(f"✅ Segmentation complete! {segmentation_result['total_layers']} layers extracted.")
        
        # Return combined result
        return {
            "success": True,
            "edited_image": edited_image,
            # "new_layers": segmentation_result["layers"],
            "message": "Edit complete"
        }