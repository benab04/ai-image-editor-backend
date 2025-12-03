"""
Service for Drag and Drop (DND) / Object Relocation functionality
"""
import os
import sys
import base64
import json
import requests
import numpy as np
import cv2
import traceback
from io import BytesIO
from PIL import Image
from typing import List, Optional, Dict, Any
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

SAM3_URL = f'{os.getenv("SAM3_URL")}/segment'

FLUX_URL = f'{os.getenv("FLUX_URL")}/generate'

LAMA_URL = f'{os.getenv("LAMA_URL")}/inpaint'

# Development mode - set to False in production
DEVELOPMENT_MODE = False


class DNDService:
    """
    Service class for object relocation in images.
    Encapsulates all image processing, math, and external API calls.
    """
    
    @staticmethod
    def create_debug_folder() -> str:
        """Create a debug folder with current timestamp and return its path."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Saves in a 'debug_runs' folder at the project root
        debug_folder = os.path.join(os.getcwd(), "debug_runs", timestamp)
        os.makedirs(debug_folder, exist_ok=True)
        return debug_folder
    
    @staticmethod
    def keep_largest_white_region(mask_base64: str) -> str:
        """
        Keeps only the largest white (connected) region in the mask.
        Helps remove noise from SAM3 segmentation.
        """
        # Decode mask
        mask_bytes = base64.b64decode(mask_base64)
        nparr = np.frombuffer(mask_bytes, np.uint8)
        mask = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        
        # Find all connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        # If no white regions found, return original
        if num_labels <= 1:
            return mask_base64
        
        # Get areas of all components (excluding background at index 0)
        areas = stats[1:, cv2.CC_STAT_AREA]
        
        # Find label of largest component
        largest_label = np.argmax(areas) + 1
        
        # Create new mask
        filtered_mask = np.zeros_like(mask)
        filtered_mask[labels == largest_label] = 255
        
        # Encode back to base64
        _, buffer = cv2.imencode('.png', filtered_mask)
        return base64.b64encode(buffer).decode('utf-8')
    
    @staticmethod
    def save_debug_image(debug_folder: Optional[str], filename: str, image_data, is_base64: bool = False):
        """
        Save an image for debugging purposes.
        Handles Base64 strings, Numpy arrays, and PIL Images.
        """
        if debug_folder is None:
            return  # Skip if debug disabled
            
        filepath = os.path.join(debug_folder, f"{filename}.png")
        
        try:
            if is_base64:
                img_bytes = base64.b64decode(image_data)
                img = Image.open(BytesIO(img_bytes))
                img.save(filepath)
            elif isinstance(image_data, np.ndarray):
                # Handle boolean arrays
                if image_data.dtype == bool:
                    image_data = image_data.astype(np.uint8) * 255
                img = Image.fromarray(image_data.astype(np.uint8))
                img.save(filepath)
            elif isinstance(image_data, Image.Image):
                image_data.save(filepath)
            
            print(f"  [DEBUG] Saved: {filepath}")
        except Exception as e:
            print(f"  [DEBUG] Failed to save {filename}: {str(e)}")

    @staticmethod
    def decode_base64_image(base64_string: str) -> Image.Image:
        """Helper to safely decode base64 to PIL Image."""
        try:
            image_bytes = base64.b64decode(base64_string)
            return Image.open(BytesIO(image_bytes))
        except Exception:
            raise ValueError("Invalid image_base64 string provided")
    
    @staticmethod
    def decode_image_bytes(image_bytes: bytes) -> Image.Image:
        """Helper to decode image bytes to PIL Image."""
        try:
            return Image.open(BytesIO(image_bytes))
        except Exception:
            raise ValueError("Invalid image bytes provided")

    # -------------------------------------------------------------------------
    # External API Wrappers
    # -------------------------------------------------------------------------
    
    @staticmethod
    def call_sam3_api(image_bytes: bytes, points) -> dict:
        """Call SAM3 API for segmentation using Multipart/Form-Data."""
        # Prepare the file
        files = {
            'file': ('image.jpg', image_bytes, 'image/jpeg')
        }
        
        data = {}
        if points:
            # Stringify for form-data
            data['points'] = json.dumps(points)
        
        api_url = f'{SAM3_URL}'
        
        response = requests.post(
            api_url,
            files=files,
            data=data,
            timeout=120
        )
        
        if response.status_code != 200:
            raise Exception(f"SAM3 API error: {response.text}")
        
        return response.json()
    
    @staticmethod
    def call_flux_api(
        prompt: str, 
        images_base64: List[str], 
        num_inference_steps: int = 10, 
        guidance_scale: float = 4.5, 
        seed: int = 42
    ) -> str:
        """Call Flux API for image generation/fusion."""
        payload = {
            "prompt": prompt,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "images_base64": images_base64
        }
        
        response = requests.post(
            FLUX_URL,
            json=payload,
            headers={'Content-Type': 'application/json'},
            timeout=120
        )
        
        if response.status_code != 200:
            raise Exception(f"Flux API error: {response.text}")
        
        return response.json()["image"]
    
    @staticmethod
    def call_lama_api(image_bytes: bytes, mask_bytes: bytes) -> bytes:
        """Call LaMa API for inpainting."""
        # Prepare files for multipart/form-data
        files = {
            'image': ('image.jpg', image_bytes, 'image/jpeg'),
            'mask': ('mask.png', mask_bytes, 'image/png')
        }
        
        response = requests.post(
            LAMA_URL,
            files=files,
            timeout=120
        )
        
        if response.status_code != 200:
            raise Exception(f"LaMa API error: {response.text}")
        
        result = response.json()
        # Decode base64 response to bytes
        return base64.b64decode(result["image_base64"])

    # -------------------------------------------------------------------------
    # Core Logic
    # -------------------------------------------------------------------------

    # @staticmethod
    # def relocate_object(
    #     image_base64: str,
    #     old_coordinates: List[int],
    #     new_coordinates: List[int],
    #     enable_debug: bool = False
    # ) -> Dict[str, Any]:
    #     """
    #     Main pipeline: Relocate an object in an image from old to new coordinates.
        
    #     Flow:
    #     1. SAM3 Segmentation
    #     2. Mask Expansion & Inversion
    #     3. Shift Object Math (NumPy)
    #     4. LaMa Inpainting (Remove old object)
    #     5. Flux Pass 1 (Cleanup shadows)
    #     6. Flux Pass 2 (Fusion of shifted object + cleaned background)
    #     """
        
    #     # Determine debug status
    #     # debug_enabled = DEVELOPMENT_MODE or enable_debug
    #     debug_enabled = False
    #     debug_folder = None
        
    #     if debug_enabled:
    #         debug_folder = DNDService.create_debug_folder()
    #         print(f"[DEBUG] Debug folder created: {debug_folder}")
        
    #     # Step 1: SAM3 Segmentation
    #     print("Step 1: Calling SAM3 API for segmentation...")
    #     sam3_result = DNDService.call_sam3_api(image_base64, [old_coordinates])
        
    #     # Debug: Save Original
    #     DNDService.save_debug_image(debug_folder, "01_original_input", image_base64, is_base64=True)
        
    #     # Extract and Clean Mask
    #     final_mask_to_remove_base64 = sam3_result["masks_base64"][1]
    #     final_mask_to_remove_base64 = DNDService.keep_largest_white_region(final_mask_to_remove_base64)
        
    #     # Debug: Save Mask
    #     DNDService.save_debug_image(debug_folder, "02_sam3_mask", final_mask_to_remove_base64, is_base64=True)
        
    #     # Decode mask for processing
    #     mask_bytes = base64.b64decode(final_mask_to_remove_base64)
    #     mask_image = Image.open(BytesIO(mask_bytes)).convert('L')
    #     mask_array = np.array(mask_image)
    #     mask_binary = (mask_array > 128).astype(np.uint8)
        
    #     # Step 2: Expand Mask (Dilation)
    #     print("Step 2: Expanding mask...")
    #     kernel_size = int(max(mask_binary.shape) * 0.05)  # 5% of image size
    #     if kernel_size % 2 == 0:
    #         kernel_size += 1
    #     kernel = np.ones((kernel_size, kernel_size), np.uint8)
    #     mask_expanded = cv2.dilate(mask_binary, kernel, iterations=1)
        
    #     # Debug: Save Masks
    #     DNDService.save_debug_image(debug_folder, "03_mask_binary", np.where(mask_binary==1, 255, 0))
    #     DNDService.save_debug_image(debug_folder, "04_mask_expanded", np.where(mask_expanded==1, 255, 0))
        
    #     # Step 3: Create Hole (Remove Object)
    #     inverted_mask = 1 - mask_expanded
    #     original_image = DNDService.decode_base64_image(image_base64).convert('RGB')
    #     original_array = np.array(original_image)
        
    #     inverted_mask_3channel = np.stack([inverted_mask] * 3, axis=-1)
    #     image_with_hole = original_array * inverted_mask_3channel
        
    #     # Debug: Save Hole Image
    #     DNDService.save_debug_image(debug_folder, "05_image_with_hole", image_with_hole)
        
    #     # Step 4: Create Shifted Image (The "Drag & Drop" Math)
    #     print("Step 4: Creating shifted image...")
        
    #     # We reload fresh to ensure no inplace modification issues
    #     original_image_fresh = DNDService.decode_base64_image(image_base64).convert('RGB')
    #     original_array_fresh = np.array(original_image_fresh)
        
    #     # Extract object
    #     mask_3channel = np.stack([mask_binary] * 3, axis=-1)
    #     extracted_object = original_array_fresh * mask_3channel
        
    #     # Calculate Bounding Box
    #     rows = np.any(mask_binary, axis=1)
    #     cols = np.any(mask_binary, axis=0)
    #     rmin, rmax = np.where(rows)[0][[0, -1]]
    #     cmin, cmax = np.where(cols)[0][[0, -1]]
        
    #     # Calculate Offsets
    #     object_center_x = (cmin + cmax) // 2
    #     object_center_y = (rmin + rmax) // 2
    #     offset_x = new_coordinates[0] - object_center_x
    #     offset_y = new_coordinates[1] - object_center_y

    #     # Initialize New Image
    #     new_image = np.zeros_like(original_array)
        
    #     # Calculate Destination Bounds
    #     new_rmin = max(0, rmin + offset_y)
    #     new_rmax = min(new_image.shape[0], rmax + offset_y + 1)
    #     new_cmin = max(0, cmin + offset_x)
    #     new_cmax = min(new_image.shape[1], cmax + offset_x + 1)

    #     # Calculate Source Bounds
    #     src_rmin = rmin + (new_rmin - (rmin + offset_y))
    #     src_rmax = rmax + 1 + (new_rmax - (rmax + offset_y + 1))
    #     src_cmin = cmin + (new_cmin - (cmin + offset_x))
    #     src_cmax = cmax + 1 + (new_cmax - (cmax + offset_x + 1))

    #     # Perform the Shift (Object)
    #     new_image[new_rmin:new_rmax, new_cmin:new_cmax] = extracted_object[src_rmin:src_rmax, src_cmin:src_cmax]
    #     result_image = Image.fromarray(new_image.astype(np.uint8))
        
    #     # Perform the Shift (Mask)
    #     print("Step 4b: Creating shifted mask...")
    #     shifted_mask = np.zeros_like(mask_binary)
    #     shifted_mask[new_rmin:new_rmax, new_cmin:new_cmax] = mask_binary[src_rmin:src_rmax, src_cmin:src_cmax]
        
    #     # Debug: Save Shifted Mask
    #     DNDService.save_debug_image(debug_folder, "06a_shifted_mask", np.where(shifted_mask==1, 255, 0))
        
    #     # Create image with hole at NEW position
    #     inverted_shifted_mask = 1 - shifted_mask
    #     inverted_shifted_mask_3channel = np.stack([inverted_shifted_mask] * 3, axis=-1)
    #     image_with_hole_at_new_position = original_array_fresh * inverted_shifted_mask_3channel
        
    #     # Debug: Save Hole at New Pos
    #     DNDService.save_debug_image(debug_folder, "06b_image_with_hole_at_new_position", image_with_hole_at_new_position)
        
    #     # Encode shifted components for later
    #     shifted_img_buffer = BytesIO()
    #     result_image.save(shifted_img_buffer, format='PNG')
    #     shifted_img_base64 = base64.b64encode(shifted_img_buffer.getvalue()).decode('utf-8')
        
    #     # Debug: Save Shifted Object
    #     DNDService.save_debug_image(debug_folder, "06c_shifted_object", shifted_img_base64, is_base64=True)
        
    #     # Step 5: LaMa Inpainting (Fill the old hole)
    #     print("Step 5: Performing LaMa inpainting...")
    #     mask_for_lama = (mask_expanded * 255).astype(np.uint8)

    #     # Encode for API
    #     image_pil = Image.fromarray(image_with_hole.astype(np.uint8))
    #     image_buffer = BytesIO()
    #     image_pil.save(image_buffer, format='JPEG')
    #     image_base64_for_lama = base64.b64encode(image_buffer.getvalue()).decode('utf-8')

    #     mask_pil = Image.fromarray(mask_for_lama)
    #     mask_buffer = BytesIO()
    #     mask_pil.save(mask_buffer, format='PNG')
    #     mask_base64_for_lama = base64.b64encode(mask_buffer.getvalue()).decode('utf-8')

    #     # Call LaMa
    #     inpainted_base64 = DNDService.call_lama_api(image_base64_for_lama, mask_base64_for_lama)
        
    #     # Debug: Save LaMa Result
    #     DNDService.save_debug_image(debug_folder, "07_lama_inpainted", inpainted_base64, is_base64=True)
        
    #     # Step 6: Flux Shadow Removal
    #     print("Step 6: Calling Flux API for shadow removal...")
    #     remove_shadow_prompt = "no translucent objects or smudges in the image"
        
    #     flux_result_base64 = DNDService.call_flux_api(
    #         prompt=remove_shadow_prompt,
    #         images_base64=[inpainted_base64],
    #         num_inference_steps=10
    #     )
        
    #     # Debug: Save Flux Shadow Result
    #     DNDService.save_debug_image(debug_folder, "08_flux_shadow_removed", flux_result_base64, is_base64=True)
        
    #     # Step 6b: Create Hole in Flux Result (at NEW position)
    #     print("Step 6b: Creating hole in flux result at new position...")
        
    #     flux_result_bytes = base64.b64decode(flux_result_base64)
    #     flux_result_image = Image.open(BytesIO(flux_result_bytes)).convert('RGB')
    #     flux_result_array = np.array(flux_result_image)
        
    #     # Resize shifted mask to match flux result dimensions if needed
    #     # (Important logic from original file)
    #     if flux_result_array.shape[:2] != shifted_mask.shape:
    #         shifted_mask_resized = cv2.resize(shifted_mask, 
    #                                          (flux_result_array.shape[1], flux_result_array.shape[0]), 
    #                                          interpolation=cv2.INTER_NEAREST)
    #         inverted_shifted_mask_resized = 1 - shifted_mask_resized
    #     else:
    #         inverted_shifted_mask_resized = 1 - shifted_mask
        
    #     # Create hole
    #     inverted_shifted_mask_3ch = np.stack([inverted_shifted_mask_resized] * 3, axis=-1)
    #     flux_result_with_hole = flux_result_array * inverted_shifted_mask_3ch
        
    #     # Debug: Save Flux Result with Hole
    #     DNDService.save_debug_image(debug_folder, "08b_flux_result_with_hole", flux_result_with_hole)
        
    #     # Encode for next Flux step
    #     flux_result_with_hole_pil = Image.fromarray(flux_result_with_hole.astype(np.uint8))
    #     flux_result_with_hole_buffer = BytesIO()
    #     flux_result_with_hole_pil.save(flux_result_with_hole_buffer, format='JPEG')
    #     flux_result_with_hole_base64 = base64.b64encode(flux_result_with_hole_buffer.getvalue()).decode('utf-8')
        
    #     # Step 7: Flux Fusion/Blending
    #     print("Step 7: Calling Flux API for fusion/blending...")
    #     fusion_prompt = "inpaint the second image using the first image and make the first image, make the object small or big depending on the size in the first image, blend the object naturally into the scene. also remove weird shadows or reflections, if any"
        
    #     final_result_base64 = DNDService.call_flux_api(
    #         prompt=fusion_prompt,
    #         images_base64=[shifted_img_base64, flux_result_with_hole_base64],
    #         num_inference_steps=10
    #     )
        
    #     # Debug: Save Final
    #     DNDService.save_debug_image(debug_folder, "09_final_result", final_result_base64, is_base64=True)
        
    #     print("✅ Object Relocation Logic Complete!")

    #     # Return Success Response (Dictionary)
    #     return {
    #         "success": True,
    #         "image_base64": final_result_base64,
    #         "message": "Object relocated successfully",
    #         "metadata": {
    #             "debug_folder": debug_folder if debug_enabled else None,
    #             "old_coordinates": old_coordinates,
    #             "new_coordinates": new_coordinates,
    #             "mask_area": int(np.sum(mask_binary)),
    #             "processing_time": "N/A" # Placeholder, handled by router if needed
    #         }
    #     }

    @staticmethod
    def relocate_object(
        image_bytes: bytes,
        old_coordinates: List[int],
        new_coordinates: List[int],
        enable_debug: bool = False
    ) -> Dict[str, Any]:
        """
        Optimized pipeline: Relocate an object in an image from old to new coordinates.
        
        Flow:
        1. SAM3 Segmentation
        2. Mask Expansion & Inversion
        3. Shift Object Math (NumPy)
        4. LaMa Inpainting (Remove old object)
        5. Flux Pass 1 (Cleanup shadows)
        6. Flux Pass 2 (Fusion of shifted object + cleaned background)
        """
        
        # Determine debug status
        debug_enabled = False
        debug_folder = None
        
        if debug_enabled:
            debug_folder = DNDService.create_debug_folder()
            print(f"[DEBUG] Debug folder created: {debug_folder}")
        
        # Decode original image ONCE at the start (directly from bytes, no base64 conversion needed)
        original_image = DNDService.decode_image_bytes(image_bytes).convert('RGB')
        original_array = np.array(original_image)
        
        # Step 1: SAM3 Segmentation
        print("Step 1: Calling SAM3 API for segmentation...")
        sam3_result = DNDService.call_sam3_api(image_bytes, [old_coordinates])
        
        # Debug: Save Original
        # DNDService.save_debug_image(debug_folder, "01_original_input", image_base64, is_base64=True)
        
        # Extract and Clean Mask
        final_mask_to_remove_base64 = sam3_result["masks_base64"][1]
        final_mask_to_remove_base64 = DNDService.keep_largest_white_region(final_mask_to_remove_base64)
        
        # Debug: Save Mask
        # DNDService.save_debug_image(debug_folder, "02_sam3_mask", final_mask_to_remove_base64, is_base64=True)
        
        # Decode mask ONCE
        mask_bytes = base64.b64decode(final_mask_to_remove_base64)
        mask_image = Image.open(BytesIO(mask_bytes)).convert('L')
        mask_array = np.array(mask_image)
        mask_binary = (mask_array > 128).astype(np.uint8)
        
        # Step 2: Expand Mask (Dilation)
        print("Step 2: Expanding mask...")
        kernel_size = int(max(mask_binary.shape) * 0.05)  # 5% of image size
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        mask_expanded = cv2.dilate(mask_binary, kernel, iterations=1)
        
        # Debug: Save Masks
        # DNDService.save_debug_image(debug_folder, "03_mask_binary", np.where(mask_binary==1, 255, 0))
        # DNDService.save_debug_image(debug_folder, "04_mask_expanded", np.where(mask_expanded==1, 255, 0))
        
        # Step 3: Create Hole (Remove Object)
        inverted_mask = 1 - mask_expanded
        inverted_mask_3channel = np.stack([inverted_mask] * 3, axis=-1)
        image_with_hole = original_array * inverted_mask_3channel
        
        # Step 3b: Create tight bounding box around the hole
        print("Step 3b: Creating tight bounding box around hole...")
        # Find bounding box of the expanded mask (where the hole is)
        rows = np.any(mask_expanded, axis=1)
        cols = np.any(mask_expanded, axis=0)
        rmin_hole, rmax_hole = np.where(rows)[0][[0, -1]]
        cmin_hole, cmax_hole = np.where(cols)[0][[0, -1]]
        
        # Crop the image with hole to the bounding box
        image_with_hole_cropped = image_with_hole[rmin_hole:rmax_hole+1, cmin_hole:cmax_hole+1]
        
        # Also crop the mask for this region
        mask_expanded_cropped = mask_expanded[rmin_hole:rmax_hole+1, cmin_hole:cmax_hole+1]
        
        # Debug: Save cropped versions
        DNDService.save_debug_image(debug_folder, "05a_image_with_hole_cropped", image_with_hole_cropped)
        DNDService.save_debug_image(debug_folder, "05b_mask_expanded_cropped", np.where(mask_expanded_cropped==1, 255, 0))
        
        # Debug: Save Hole Image (full)
        # DNDService.save_debug_image(debug_folder, "05_image_with_hole", image_with_hole)
        
        # Step 4: Create Shifted Image (The "Drag & Drop" Math)
        print("Step 4: Creating shifted image...")
        
        # Extract object using original array (no need to reload)
        mask_3channel = np.stack([mask_binary] * 3, axis=-1)
        extracted_object = original_array * mask_3channel
        
        # Calculate Bounding Box
        rows = np.any(mask_binary, axis=1)
        cols = np.any(mask_binary, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        
        # Calculate Offsets
        object_center_x = (cmin + cmax) // 2
        object_center_y = (rmin + rmax) // 2
        offset_x = new_coordinates[0] - object_center_x
        offset_y = new_coordinates[1] - object_center_y

        # Initialize New Image
        new_image = np.zeros_like(original_array)
        
        # Calculate Destination Bounds
        new_rmin = max(0, rmin + offset_y)
        new_rmax = min(new_image.shape[0], rmax + offset_y + 1)
        new_cmin = max(0, cmin + offset_x)
        new_cmax = min(new_image.shape[1], cmax + offset_x + 1)

        # Calculate Source Bounds
        src_rmin = rmin + (new_rmin - (rmin + offset_y))
        src_rmax = rmax + 1 + (new_rmax - (rmax + offset_y + 1))
        src_cmin = cmin + (new_cmin - (cmin + offset_x))
        src_cmax = cmax + 1 + (new_cmax - (cmax + offset_x + 1))

        # Perform the Shift (Object)
        new_image[new_rmin:new_rmax, new_cmin:new_cmax] = extracted_object[src_rmin:src_rmax, src_cmin:src_cmax]
        
        # Perform the Shift (Mask)
        print("Step 4b: Creating shifted mask...")
        shifted_mask = np.zeros_like(mask_binary)
        shifted_mask[new_rmin:new_rmax, new_cmin:new_cmax] = mask_binary[src_rmin:src_rmax, src_cmin:src_cmax]
        
        # Debug: Save Shifted Mask
        DNDService.save_debug_image(debug_folder, "06a_shifted_mask", np.where(shifted_mask==1, 255, 0))
        
        # Create image with hole at NEW position
        inverted_shifted_mask = 1 - shifted_mask
        inverted_shifted_mask_3channel = np.stack([inverted_shifted_mask] * 3, axis=-1)
        image_with_hole_at_new_position = original_array * inverted_shifted_mask_3channel
        
        # Debug: Save Hole at New Pos
        DNDService.save_debug_image(debug_folder, "06b_image_with_hole_at_new_position", image_with_hole_at_new_position)
        
        # Store shifted object image for later use (keep as PIL Image, convert to base64 only when needed for Flux API)
        shifted_img_pil = Image.fromarray(new_image.astype(np.uint8))
        
        # Debug: Save Shifted Object
        DNDService.save_debug_image(debug_folder, "06c_shifted_object", shifted_img_pil)
        
        # Step 5: LaMa Inpainting (Fill the old hole)
        print("Step 5: Performing LaMa inpainting...")
        mask_for_lama = (mask_expanded * 255).astype(np.uint8)

        # Prepare image and mask bytes for API
        image_pil = Image.fromarray(image_with_hole.astype(np.uint8))
        image_buffer = BytesIO()
        image_pil.save(image_buffer, format='JPEG')
        image_bytes_for_lama = image_buffer.getvalue()

        mask_pil = Image.fromarray(mask_for_lama)
        mask_buffer = BytesIO()
        mask_pil.save(mask_buffer, format='PNG')
        mask_bytes_for_lama = mask_buffer.getvalue()

        # Call LaMa
        inpainted_bytes = DNDService.call_lama_api(image_bytes_for_lama, mask_bytes_for_lama)
        
        # Decode inpainted result to PIL Image for processing
        inpainted_image = Image.open(BytesIO(inpainted_bytes)).convert('RGB')
        
        # Debug: Save LaMa Result
        DNDService.save_debug_image(debug_folder, "07_lama_inpainted", inpainted_image)
        
        # Step 6: Flux Shadow Removal
        print("Step 6: Calling Flux API for shadow removal...")
        # remove_shadow_prompt = "no translucent objects or smudges in the image"
        remove_shadow_prompt = "Clean background. Remove the object completely. Fill the masked area with natural background details. Match lighting, texture, shadows and color. Make it seamless and realistic. Nothing should be placed in the masked area."
        
        # Convert to base64 only for Flux API call
        inpainted_buffer = BytesIO()
        inpainted_image.save(inpainted_buffer, format='JPEG')
        inpainted_base64 = base64.b64encode(inpainted_buffer.getvalue()).decode('utf-8')
        
        flux_result_base64 = DNDService.call_flux_api(
            prompt=remove_shadow_prompt,
            images_base64=[inpainted_base64],
            num_inference_steps=10
        )
        
        # Step 6b: Create Hole in Flux Result (at NEW position)
        print("Step 6b: Creating hole in flux result at new position...")
        
        # Decode flux result ONCE (from base64 returned by API)
        flux_result_bytes = base64.b64decode(flux_result_base64)
        flux_result_image = Image.open(BytesIO(flux_result_bytes)).convert('RGB')
        flux_result_array = np.array(flux_result_image)
        
        # Debug: Save Flux Shadow Result
        DNDService.save_debug_image(debug_folder, "08_flux_shadow_removed", flux_result_image)
        
        # Resize shifted mask if needed
        if flux_result_array.shape[:2] != shifted_mask.shape:
            shifted_mask_resized = cv2.resize(shifted_mask, 
                                            (flux_result_array.shape[1], flux_result_array.shape[0]), 
                                            interpolation=cv2.INTER_NEAREST)
            inverted_shifted_mask_resized = 1 - shifted_mask_resized
        else:
            inverted_shifted_mask_resized = 1 - shifted_mask
        
        # Create hole
        inverted_shifted_mask_3ch = np.stack([inverted_shifted_mask_resized] * 3, axis=-1)
        flux_result_with_hole = flux_result_array * inverted_shifted_mask_3ch
        
        # Debug: Save Flux Result with Hole
        DNDService.save_debug_image(debug_folder, "08b_flux_result_with_hole", flux_result_with_hole)
        
        # Convert to base64 for Flux API calls (only when needed)
        flux_result_with_hole_pil = Image.fromarray(flux_result_with_hole.astype(np.uint8))
        flux_result_with_hole_buffer = BytesIO()
        flux_result_with_hole_pil.save(flux_result_with_hole_buffer, format='JPEG')
        flux_result_with_hole_base64 = base64.b64encode(flux_result_with_hole_buffer.getvalue()).decode('utf-8')
        
        # Convert shifted image to base64 for Flux API
        shifted_img_buffer = BytesIO()
        shifted_img_pil.save(shifted_img_buffer, format='PNG')
        shifted_img_base64 = base64.b64encode(shifted_img_buffer.getvalue()).decode('utf-8')
        
        # Step 7: Flux Fusion/Blending
        print("Step 7: Calling Flux API for fusion/blending...")
        fusion_prompt = "inpaint the second image using the first image and make the first image, make the object small or big depending on the size in the first image, blend the object naturally into the scene. also remove weird shadows or reflections, if any"
        
        final_result_base64 = DNDService.call_flux_api(
            prompt=fusion_prompt,
            images_base64=[shifted_img_base64, flux_result_with_hole_base64],
            num_inference_steps=10
        )
        
        # Debug: Save Final
        DNDService.save_debug_image(debug_folder, "09_final_result", final_result_base64, is_base64=True)
        
        print("✅ Object Relocation Logic Complete!")

        # Return Success Response (Dictionary)
        return {
            "success": True,
            "image_base64": final_result_base64,
            "message": "Object relocated successfully",
            "metadata": {
                "debug_folder": debug_folder if debug_enabled else None,
                "old_coordinates": old_coordinates,
                "new_coordinates": new_coordinates,
                "mask_area": int(np.sum(mask_binary)),
                "processing_time": "N/A"
            }
        }