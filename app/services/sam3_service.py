"""
Service for SAM3 Segmentation functionality
"""
import os
import time
import base64
import requests
import traceback
from io import BytesIO
from PIL import Image
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv
import numpy as np
import cv2 
import io

load_dotenv()

SAM3_URL = f'{os.getenv("SAM3_URL")}'

# Development mode - set to False in production
DEVELOPMENT_MODE = False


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
    # External API Wrappers
    # -------------------------------------------------------------------------
    
    @staticmethod
    def call_sam3_segment_api(image_base64: str, points: Optional[List[List[int]]] = None) -> dict:
        """
        Call SAM3 API for point-based segmentation.
        
        Args:
            image_base64: Base64 encoded image string
            points: Optional list of points [[x1, y1], [x2, y2], ...]
        
        Returns:
            Dictionary with masks and overlays
        """
        payload = {
            "image_base64": image_base64,
        }
        if points:
            payload["points"] = points
        
        # Construct API URL - use /segment endpoint
        api_url = f'{SAM3_URL}/segment' 
        
        response = requests.post(
            api_url,
            json=payload,
            headers={'Content-Type': 'application/json'},
            timeout=120
        )
        
        if response.status_code != 200:
            raise Exception(f"SAM3 API error: {response.text}")
        
        return response.json()
    
    @staticmethod
    def call_sam3_segment_box_api(
        image_base64: str, 
        boxes: List[List[int]], 
        box_labels: Optional[List[int]] = None
    ) -> dict:
        """
        Call SAM3 API for bounding box-based segmentation.
        
        Args:
            image_base64: Base64 encoded image string
            boxes: List of bounding boxes in xyxy format [[x1, y1, x2, y2], ...]
            box_labels: Optional list of labels for each box (1=positive, 0=negative)
        
        Returns:
            Dictionary with masks and overlays
        """
        payload = {
            "image_base64": image_base64,
            "boxes": boxes,
        }
        if box_labels:
            payload["box_labels"] = box_labels
        
        # Construct API URL - use /segment_box endpoint
        base_url = SAM3_URL
        # Remove /segment if present to get base URL
        if base_url.endswith("/segment"):
            base_url = base_url.rsplit("/segment", 1)[0]
        api_url = f"{base_url}/segment_box"
        
        response = requests.post(
            api_url,
            json=payload,
            headers={'Content-Type': 'application/json'},
            timeout=120
        )
        
        if response.status_code != 200:
            raise Exception(f"SAM3 API error: {response.text}")
        
        return response.json()
    
    # -------------------------------------------------------------------------
    # Core Logic
    # -------------------------------------------------------------------------
    
    @staticmethod
    def segment_with_points(
        image_base64: str,
        points: Optional[List[List[int]]] = None
    ) -> Dict[str, Any]:
        """
        Perform image segmentation using point prompts with SAM3.
        
        Args:
            image_base64: Base64 encoded image string
            points: Optional list of points [[x1, y1], [x2, y2], ...]
            
        Returns:
            Dictionary containing masks, overlays, and metadata
        """
        start_time = time.time()
        def keep_largest_white_region(mask_base64):
            """
            Keeps only the largest white (connected) region in the mask and makes all other regions black.
            
            Args:
                mask_base64: Base64 encoded mask image
                
            Returns:
                Base64 encoded mask with only the largest white region
            """
            # Decode mask
            mask_bytes = base64.b64decode(mask_base64)
            nparr = np.frombuffer(mask_bytes, np.uint8)
            mask = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            
            # Find all connected components
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            
            # Find the largest component (excluding background which is label 0)
            if num_labels <= 1:
                # No white regions found, return original mask
                return mask_base64
            
            # Get areas of all components (excluding background at index 0)
            areas = stats[1:, cv2.CC_STAT_AREA]
            
            # Find the label of the largest component (add 1 because we excluded background)
            largest_label = np.argmax(areas) + 1
            
            # Create new mask with only the largest component
            filtered_mask = np.zeros_like(mask)
            filtered_mask[labels == largest_label] = 255
            
            # Encode back to base64
            _, buffer = cv2.imencode('.png', filtered_mask)
            filtered_mask_base64 = base64.b64encode(buffer).decode('utf-8')
            
            return filtered_mask_base64
        print("Step 1: Calling SAM3 API for point-based segmentation...")
        if points:
            print(f"   Using {len(points)} point(s): {points}")
        else:
            print("   Automatic segmentation (no points provided)")
        
        try:
            # Call SAM3 API
            result = SAM3Service.call_sam3_segment_api(image_base64, points)
            # print(sam3_result)
            processing_time = round(time.time() - start_time, 2)
            

            # if response.status_code == 200:
            # result = response.json()
            mask_base64 = result["masks_base64"][1]  # Using the second mask
            mask_base64 = keep_largest_white_region(mask_base64)
            mask_bytes = base64.b64decode(mask_base64)
            mask_image = Image.open(io.BytesIO(mask_bytes))
            mask_array = np.array(mask_image)

            # Convert mask to binary (0 or 1)
            if len(mask_array.shape) == 3:
                mask_array = mask_array[:, :, 0]  # Take first channel if RGB
            mask_binary = (mask_array > 128).astype(np.uint8)

            # Find bounding box of the segmented object
            rows = np.any(mask_binary, axis=1)
            cols = np.any(mask_binary, axis=0)
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]
            
            # Add some padding around the object (5% of the bounding box size)
            height = rmax - rmin
            width = cmax - cmin
            padding_y = int(height * 0.05)
            padding_x = int(width * 0.05)
            
            # Apply padding with bounds checking
            rmin = max(0, rmin - padding_y)
            rmax = min(mask_binary.shape[0] - 1, rmax + padding_y)
            cmin = max(0, cmin - padding_x)
            cmax = min(mask_binary.shape[1] - 1, cmax + padding_x)

            # load the original image as array
            image_bytes = base64.b64decode(image_base64)
            image = Image.open(io.BytesIO(image_bytes))
            original_array = np.array(image.convert('RGB'))

            # Create RGBA image with transparent background
            extracted_rgba = np.zeros((original_array.shape[0], original_array.shape[1], 4), dtype=np.uint8)
            
            # Copy RGB channels from original image
            extracted_rgba[:, :, :3] = original_array
            
            # Set alpha channel: 255 (opaque) where mask is 1, 0 (transparent) where mask is 0
            extracted_rgba[:, :, 3] = mask_binary * 255

            # Crop to bounding box (zoom into the object)
            cropped_rgba = extracted_rgba[rmin:rmax+1, cmin:cmax+1]

            # convert extracted object to image and return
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

            # # Format response
            # result = {
            #     "success": True,
            #     "num_masks": sam3_result.get("num_masks", 0),
            #     "mask_shape": sam3_result.get("mask_shape", []),
            #     "image_shape": sam3_result.get("image_shape", []),
            #     "masks_base64": sam3_result.get("masks_base64", []),
            #     "overlays_base64": sam3_result.get("overlays_base64", []),
            #     "metadata": {
            #         "num_masks": sam3_result.get("num_masks", 0),
            #         "mask_shape": sam3_result.get("mask_shape", []),
            #         "image_shape": sam3_result.get("image_shape", []),
            #         "processing_time": processing_time
            #     },
            #     "message": f"SAM3 segmentation completed successfully in {processing_time}s!"
            # }
            
            print(f"✅ SAM3 segmentation complete!")
            
            return result
            
        except requests.exceptions.RequestException as e:
            error_msg = f"Failed to connect to SAM3 API: {str(e)}"
            print(f"❌ {error_msg}")
            raise Exception(error_msg)
        except Exception as e:
            error_msg = f"SAM3 segmentation error: {str(e)}"
            print(f"❌ {error_msg}")
            traceback.print_exc()
            raise Exception(error_msg)
    
    @staticmethod
    def segment_with_boxes(
        image_base64: str,
        boxes: List[List[int]],
        box_labels: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """
        Perform image segmentation using bounding box prompts with SAM3.
        
        Args:
            image_base64: Base64 encoded image string
            boxes: List of bounding boxes in xyxy format [[x1, y1, x2, y2], ...]
            box_labels: Optional list of labels for each box (1=positive, 0=negative)
            
        Returns:
            Dictionary containing masks, overlays, and metadata
        """
        start_time = time.time()
        
        print("Step 1: Calling SAM3 API for box-based segmentation...")
        print(f"   Using {len(boxes)} bounding box(es): {boxes}")
        if box_labels:
            print(f"   Box labels: {box_labels}")
        
        try:
            # Call SAM3 API
            sam3_result = SAM3Service.call_sam3_segment_box_api(image_base64, boxes, box_labels)
            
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
            
        except requests.exceptions.RequestException as e:
            error_msg = f"Failed to connect to SAM3 API: {str(e)}"
            print(f"❌ {error_msg}")
            raise Exception(error_msg)
        except Exception as e:
            error_msg = f"SAM3 segmentation error: {str(e)}"
            print(f"❌ {error_msg}")
            traceback.print_exc()
            raise Exception(error_msg)
