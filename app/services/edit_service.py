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

FLUX_URL = f'{os.getenv("FLUX_URL")}/generate'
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
        # original_image: str,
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
            "image": mask_image_,
            # "image": original_image
        }
        
        # CHANGED: async with httpx
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                FLUX_URL,
                # FLUX_FILL_URL,
                json=payload,
                headers={'Content-Type': 'application/json'}
            )
        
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

        image_bytes = base64.b64decode(edited_image)
        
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