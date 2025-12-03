"""
Service for Segment Everything functionality
"""
import os
import io
import base64
import httpx  # CHANGED: Replaced requests with httpx
import numpy as np
import cv2
from PIL import Image
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

SAM3_CREATE_MASKS_URL = f'{os.getenv("SAM3_URL")}/create-masks'


class SegmentEverythingService:
    """
    Service class for segmenting all objects in an image.
    Extracts each object as a separate transparent layer.
    """
    
    @staticmethod
    def keep_largest_white_region(mask_base64: str) -> str:
        """
        Keeps only the largest white (connected) region in the mask.
        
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
        
        # If no white regions found, return original
        if num_labels <= 1:
            return mask_base64
        
        # Get areas of all components (excluding background at index 0)
        areas = stats[1:, cv2.CC_STAT_AREA]
        
        # Find label of largest component
        largest_label = np.argmax(areas) + 1
        
        # Create new mask with only the largest component
        filtered_mask = np.zeros_like(mask)
        filtered_mask[labels == largest_label] = 255
        
        # Encode back to base64
        _, buffer = cv2.imencode('.png', filtered_mask)
        return base64.b64encode(buffer).decode('utf-8')
    
    @staticmethod
    # CHANGED: Added 'async'
    async def call_sam3_create_masks(image_base64: str) -> List[str]:
        """
        Call SAM3 API to create masks for all objects (ASYNC).
        
        Args:
            image_base64: Base64 encoded image
            
        Returns:
            List of base64 encoded masks
        """
        payload = {
            "image_base64": image_base64
        }
        
        # CHANGED: async with httpx
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                SAM3_CREATE_MASKS_URL,
                json=payload,
                headers={'Content-Type': 'application/json'}
            )
        
            if response.status_code != 200:
                raise Exception(f"SAM3 create-masks API error: {response.text}")
            
            result = response.json()
            return result["masks"]
    
    @staticmethod
    def extract_layer_from_mask(
        original_image_base64: str,
        mask_base64: str
    ) -> Dict[str, str]:
        """
        Extract a transparent RGBA layer from the original image using a mask.
        
        Args:
            original_image_base64: Base64 encoded original image
            mask_base64: Base64 encoded mask
            
        Returns:
            Dictionary with layer_image and mask_image (both base64)
        """
        # Clean mask - keep only largest white region
        cleaned_mask_base64 = SegmentEverythingService.keep_largest_white_region(mask_base64)
        
        # Decode mask
        mask_bytes = base64.b64decode(cleaned_mask_base64)
        mask_image = Image.open(io.BytesIO(mask_bytes))
        mask_array = np.array(mask_image)
        
        # Convert mask to binary (0 or 1)
        if len(mask_array.shape) == 3:
            mask_array = mask_array[:, :, 0]  # Take first channel if RGB
        mask_binary = (mask_array > 128).astype(np.uint8)
        
        # Find bounding box of the segmented object
        rows = np.any(mask_binary, axis=1)
        cols = np.any(mask_binary, axis=0)
        
        # Check if mask is empty
        if not np.any(rows) or not np.any(cols):
            return None
        
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        
        # Add 5% padding around the object
        height = rmax - rmin
        width = cmax - cmin
        padding_y = int(height * 0.05)
        padding_x = int(width * 0.05)
        
        # Apply padding with bounds checking
        rmin = max(0, rmin - padding_y)
        rmax = min(mask_binary.shape[0] - 1, rmax + padding_y)
        cmin = max(0, cmin - padding_x)
        cmax = min(mask_binary.shape[1] - 1, cmax + padding_x)
        
        # Load original image
        image_bytes = base64.b64decode(original_image_base64)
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
        
        # Convert extracted object to image
        extracted_image = Image.fromarray(cropped_rgba, mode='RGBA')
        buffered = io.BytesIO()
        extracted_image.save(buffered, format="PNG")
        layer_image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return {
            "layer_image": layer_image_base64,
            "mask_image": cleaned_mask_base64
        }
    
    @staticmethod
    # CHANGED: Added 'async'
    async def segment_everything(image_base64: str) -> Dict[str, Any]:
        """
        Main pipeline: Segment all objects in an image.
        
        Flow:
        1. Call SAM3 create-masks API
        2. For each mask:
           - Keep largest white region
           - Extract object with transparent background
           - Crop to bounding box with padding
        3. Return list of layers
        
        Args:
            image_base64: Base64 encoded input image
            
        Returns:
            Dictionary with layers list and metadata
        """
        print("Step 1: Calling SAM3 API to create masks...")
        # CHANGED: Added 'await'
        masks = await SegmentEverythingService.call_sam3_create_masks(image_base64)
        
        print(f"Step 2: Processing {len(masks)} masks...")
        layers = []
        
        for idx, mask_base64 in enumerate(masks):
            print(f"  Processing mask {idx + 1}/{len(masks)}...")
            
            layer_data = SegmentEverythingService.extract_layer_from_mask(
                original_image_base64=image_base64,
                mask_base64=mask_base64
            )
            
            # Skip empty masks
            if layer_data is not None:
                layers.append(layer_data)
        
        print(f"✅ Segmentation Complete! Extracted {len(layers)} layers.")
        
        return {
            "success": True,
            "layers": layers,
            "total_layers": len(layers),
            "message": "Segmentation complete"
        }