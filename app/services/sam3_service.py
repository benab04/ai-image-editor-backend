"""
Service for SAM3 Segmentation functionality
"""
import os
import time
import base64
import httpx  # CHANGED: Replaced requests with httpx
import traceback
import json
import io
from io import BytesIO
from PIL import Image
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv
import numpy as np
import cv2 

load_dotenv()

SAM3_URL = f'{os.getenv("SAM3_URL")}'

class SAM3Service:
    """
    Service class for SAM3 segmentation operations.
    Encapsulates all external API calls and image processing.
    """
    
    @staticmethod
    def decode_base64_image(base64_string: str) -> Image.Image:
        """Helper to safely decode base64 to PIL Image."""
        try:
            image_bytes = base64.b64decode(base64_string)
            return Image.open(BytesIO(image_bytes))
        except Exception:
            raise ValueError("Invalid image_base64 string provided")
    
    # -------------------------------------------------------------------------
    # External API Wrappers (NOW ASYNC)
    # -------------------------------------------------------------------------
    
    @staticmethod
    # CHANGED: Added 'async'
    async def call_sam3_segment_api(image_bytes: bytes, points: Optional[List[List[int]]] = None) -> dict:
        """
        Call SAM3 API for point-based segmentation (ASYNC).
        """
        # Prepare the file
        files = {
            'file': ('image.jpg', image_bytes, 'image/jpeg')
        }
        
        data = {}
        if points:
            # Stringify for form-data
            data['points'] = json.dumps(points)
        
        api_url = f'{SAM3_URL}/segment' 
        
        # CHANGED: async with httpx
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                api_url,
                files=files,
                data=data
            )
        
            if response.status_code != 200:
                raise Exception(f"SAM3 API error: {response.text}")
            
            return response.json()
    
    @staticmethod
    # CHANGED: Added 'async'
    async def call_sam3_segment_box_api(
        image_bytes: bytes, 
        boxes: List[List[int]], 
        box_labels: Optional[List[int]] = None
    ) -> dict:
        """
        Call SAM3 API for bounding box-based segmentation (ASYNC).
        """
        files = {
            'file': ('image.jpg', image_bytes, 'image/jpeg')
        }
        
        data = {
            'boxes': json.dumps(boxes)
        }
        if box_labels:
            data['box_labels'] = json.dumps(box_labels)
        
        # Ensure we hit the correct endpoint on Modal
        base_url = SAM3_URL
        if base_url.endswith("/segment"):
            base_url = base_url.rsplit("/segment", 1)[0]
        api_url = f"{base_url}/segment_box"
        
        # CHANGED: async with httpx
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                api_url,
                files=files,
                data=data
            )
        
            if response.status_code != 200:
                raise Exception(f"SAM3 API error: {response.text}")
            
            return response.json()
    
    # -------------------------------------------------------------------------
    # Core Logic
    # -------------------------------------------------------------------------
    
    @staticmethod
    # CHANGED: Added 'async'
    async def segment_with_points(
        image_bytes: bytes,
        points: Optional[List[List[int]]] = None
    ) -> Dict[str, Any]:
        """
        Perform image segmentation using point prompts with SAM3 (ASYNC).
        """
        start_time = time.time()
        
        def keep_largest_white_region(mask_base64):
            mask_bytes = base64.b64decode(mask_base64)
            nparr = np.frombuffer(mask_bytes, np.uint8)
            mask = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            
            if num_labels <= 1:
                return mask_base64
            
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest_label = np.argmax(areas) + 1
            
            filtered_mask = np.zeros_like(mask)
            filtered_mask[labels == largest_label] = 255
            
            _, buffer = cv2.imencode('.png', filtered_mask)
            return base64.b64encode(buffer).decode('utf-8')

        print("Step 1: Calling SAM3 API for point-based segmentation...")
        if points:
            print(f"   Using {len(points)} point(s): {points}")
        else:
            print("   Automatic segmentation (no points provided)")
        
        try:
            # Call SAM3 API (Raw Bytes)
            # CHANGED: Added 'await'
            result = await SAM3Service.call_sam3_segment_api(image_bytes, points)
            processing_time = round(time.time() - start_time, 2)
            
            # Post-processing logic (CPU bound - runs synchronously, which is fine for short durations)
            mask_base64 = result["masks_base64"][1] 
            mask_base64 = keep_largest_white_region(mask_base64)
            mask_bytes_decoded = base64.b64decode(mask_base64)
            mask_image = Image.open(io.BytesIO(mask_bytes_decoded))
            mask_array = np.array(mask_image)

            if len(mask_array.shape) == 3:
                mask_array = mask_array[:, :, 0]
            mask_binary = (mask_array > 128).astype(np.uint8)

            rows = np.any(mask_binary, axis=1)
            cols = np.any(mask_binary, axis=0)
            
            if not np.any(rows) or not np.any(cols):
                 # Fallback for empty mask
                 print("⚠️ Warning: No mask found, returning empty result")
                 # Logic for handling error or return original if needed
            
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]
            
            height = rmax - rmin
            width = cmax - cmin
            padding_y = int(height * 0.05)
            padding_x = int(width * 0.05)
            
            rmin = max(0, rmin - padding_y)
            rmax = min(mask_binary.shape[0] - 1, rmax + padding_y)
            cmin = max(0, cmin - padding_x)
            cmax = min(mask_binary.shape[1] - 1, cmax + padding_x)

            # Load original from RAW BYTES
            image = Image.open(io.BytesIO(image_bytes))
            original_array = np.array(image.convert('RGB'))

            extracted_rgba = np.zeros((original_array.shape[0], original_array.shape[1], 4), dtype=np.uint8)
            extracted_rgba[:, :, :3] = original_array
            extracted_rgba[:, :, 3] = mask_binary * 255
            cropped_rgba = extracted_rgba[rmin:rmax+1, cmin:cmax+1]

            extracted_image = Image.fromarray(cropped_rgba, mode='RGBA')
            buffered = io.BytesIO()
            extracted_image.save(buffered, format="PNG")
            extracted_base64 = base64.b64encode(buffered.getvalue())
            
            return {
                "success": True,
                "image_base64": f"data:image/png;base64,{extracted_base64.decode('utf-8')}",
                "bounding_box": {
                    "x": int(cmin),
                    "y": int(rmin),
                    "width": int(cmax - cmin + 1),
                    "height": int(rmax - rmin + 1)
                }
            }
            
        except Exception as e:
            error_msg = f"SAM3 segmentation error: {str(e)}"
            print(f"❌ {error_msg}")
            traceback.print_exc()
            raise Exception(error_msg)
    
    @staticmethod
    # CHANGED: Added 'async'
    async def segment_with_boxes(
        image_bytes: bytes,
        boxes: List[List[int]],
        box_labels: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """
        Perform image segmentation using bounding box prompts with SAM3 (ASYNC).
        """
        start_time = time.time()
        
        print("Step 1: Calling SAM3 API for box-based segmentation...")
        print(f"   Using {len(boxes)} bounding box(es): {boxes}")
        
        try:
            # Call SAM3 API (Raw Bytes)
            # CHANGED: Added 'await'
            sam3_result = await SAM3Service.call_sam3_segment_box_api(image_bytes, boxes, box_labels)
            
            processing_time = round(time.time() - start_time, 2)
            
            # Format response
            result = {
                "success": True,
                "num_masks": sam3_result.get("num_masks", 0),
                "mask_shape": sam3_result.get("mask_shape", []),
                "image_shape": sam3_result.get("image_shape", []),
                "input_boxes": sam3_result.get("input_boxes", boxes),
                "box_labels": sam3_result.get("box_labels", box_labels or [1] * len(boxes)),
                "masks_base64": sam3_result.get("masks_base64", []),
                "overlays_base64": sam3_result.get("overlays_base64", []),
                "metadata": {
                    "num_masks": sam3_result.get("num_masks", 0),
                    "mask_shape": sam3_result.get("mask_shape", []),
                    "image_shape": sam3_result.get("image_shape", []),
                    "processing_time": processing_time
                },
                "message": f"SAM3 box-based segmentation completed successfully in {processing_time}s!"
            }
            
            print(f"✅ SAM3 segmentation complete! Generated {result['num_masks']} mask(s)")
            
            return result
            
        except Exception as e:
            error_msg = f"SAM3 segmentation error: {str(e)}"
            print(f"❌ {error_msg}")
            traceback.print_exc()
            raise Exception(error_msg)