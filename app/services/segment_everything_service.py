"""
Service for Segment Everything functionality
"""
import os
import io
import base64
import httpx
import numpy as np
import traceback
import cv2
from PIL import Image
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from fastapi.concurrency import run_in_threadpool
# from app.utils.depth import DepthEstimation


load_dotenv()

SAM2_CREATE_MASKS_URL = f'{os.getenv("SAM2_URL")}/create-masks'
SAM3_CREATE_MASKS_URL = f'{os.getenv("SAM3_URL")}/segment-sam2'
ODISE_URL = f'{os.getenv("ODISE_URL")}/segment-odise'
DEPTH_URL=f'{os.getenv("DEPTH_URL")}/depth'

async def get_depth_map_async(rgb_array: np.ndarray, api_url: str) -> np.ndarray:
    """
    Sends an RGB numpy array to the Modal API and returns the depth map.
    """
    # 1. Convert Numpy Array -> Bytes (Simulate a file upload)
    # Ensure array is uint8 for image conversion

    if api_url.startswith("http://"):
        api_url = api_url.replace("http://", "https://")

    if rgb_array.dtype != np.uint8:
        rgb_array = rgb_array.astype(np.uint8)
    
    pil_image = Image.fromarray(rgb_array)
    
    # Save image to an in-memory buffer
    img_byte_arr = io.BytesIO()
    pil_image.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0) # Reset file pointer to beginning
    file_size_mb = len(img_byte_arr.getbuffer()) / (1024 * 1024)
    print(f"Payload size: {file_size_mb:.2f} MB")
    # 2. Prepare the multipart/form-data payload
    files = {
        'file': ('image.png', img_byte_arr, 'image/png')
    }
    print("files sent")
    # 3. Send Async Request
    async with httpx.AsyncClient(timeout=600.0) as client:
        print(f"Sending request to {api_url}...")
        response = await client.post(api_url, files=files)
        
        if response.status_code != 200:
            raise Exception(f"API Error {response.status_code}: {response.text}")

        # 4. Parse Response
        result = response.json()
        
        # The API returns 'full_data' as a list of lists (JSON)
        depth_data = result["data"]
        # print(depth_data)
        # 5. Convert back to Numpy
        depth_map = np.array(depth_data, dtype=np.float32)
        
        print(f"Received depth map with shape: {depth_map.shape}")
        return depth_map

def color_layer(img, sorted_layers):
    """
    Color layers with white background.
    
    Args:
        img: numpy array (H, W, 3) in BGR format or PIL Image
        sorted_layers: List of masks sorted by depth
    
    Returns:
        List of images with white background, each in BGR format
    """
    output_path = "object_mask"

    final_layers = []

    # Ensure img is BGR numpy array
    if isinstance(img, Image.Image):
        img = np.array(img)
        # PIL Image is RGB, convert to BGR
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    # Ensure BGR format
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected image with shape (H, W, 3), got {img.shape}")
    
    # Work with a copy to avoid modifying original
    img_work = img.copy()
    
    for i, mask in enumerate(sorted_layers):

        # Convert mask to boolean
        mask_bool = mask > 0

        # if isinstance(mask_bool, torch.Tensor):
        #     mask_bool = mask_bool.detach().cpu().numpy()

        # Alpha channel 0 (transparent) / 255 (opaque)
        alpha = (mask_bool * 255).astype(np.uint8)

        # RGB should remain original
        rgba = cv2.cvtColor(img_work, cv2.COLOR_RGB2RGBA)

        # DO NOT zero out background -> viewer sees checkerboard
        rgba[:, :, 3] = alpha

        save_image_bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        save_path = f"output/{output_path}_{i}.png"
        save_path2 = f"output_2/{output_path}_{i}.png"
        cv2.imwrite(save_path, save_image_bgra)
        cv2.imwrite(save_path2,img_work)

        final_layers.append(rgba)

    return final_layers



class SegmentEverythingService:
    """
    Service class for segmenting all objects in an image.
    Extracts each object as a separate transparent layer.
    """
    
    @staticmethod
    def keep_largest_white_region(mask_base64: str) -> str:
        """
        Keeps only the largest white (connected) region in the mask.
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
    async def call_sam3_create_masks(image_bytes: bytes) -> List[str]:
        """
        Call SAM3 API to create masks for all objects (ASYNC).
        Sends raw bytes as multipart/form-data.
        """
        files = {
            'file': ('input_image.jpg', image_bytes, 'image/jpeg')
        }
        
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(
                SAM2_CREATE_MASKS_URL,
                files=files  # Sending as file upload
            )
        
            if response.status_code != 200:
                raise Exception(f"SAM3 create-masks API error: {response.text}")
            
            result = response.json()
            return result["masks"]
    
    @staticmethod
    async def call_sam3_create_masks_segmentation(image_bytes: bytes, filename:str, filetype:str) -> List[str]:
        """
        Call SAM3 API to create masks for all objects (ASYNC).
        Sends raw bytes as multipart/form-data.
        """

        universal_vocab = (
            "person; bicycle; car; motorcycle; airplane; bus; train; truck; boat; "
            "traffic light; fire hydrant; stop sign; parking meter; bench; bird; cat; "
            "dog; horse; sheep; cow; elephant; bear; zebra; giraffe; backpack; umbrella; "
            "handbag; tie; suitcase; frisbee; skis; snowboard; sports ball; kite; "
            "baseball bat; baseball glove; skateboard; surfboard; tennis racket; bottle; "
            "wine glass; cup; fork; knife; spoon; bowl; banana; apple; sandwich; orange; "
            "broccoli; carrot; hot dog; pizza; donut; cake; chair; couch; potted plant; "
            "bed; dining table; toilet; tv; laptop; mouse; remote; keyboard; cell phone; "
            "microwave; oven; toaster; sink; refrigerator; book; clock; vase; scissors; "
            "teddy bear; hair drier; toothbrush; sky; grass; ground; road; building; tree"
        )
        # file_content = await file.read()
        files = {"file": (filename, image_bytes, filetype)}

        # files = {
        #     'file': ('input_image.jpg', image_bytes, 'image/jpeg')
        # }
        

        print("Sending odise call")

        payload = {
            'vocab': universal_vocab,
            'min_mask_relative_area': 0.005,  # 0.5% area threshold to reduce noise
            'merge_classes': 'false'          # False = Keep every instance separate
        }
        
        # print(files)
        async with httpx.AsyncClient(timeout=1800) as client:
            response = await client.post(
                ODISE_URL,
                files=files,
                data=payload 
            )
        
            if response.status_code != 200:
                raise Exception(f"SAM3 create-masks API error: {response.text}")
            
            result = response.json()
            
            return result

    @staticmethod
    def extract_layer_from_mask(
        original_image_bytes: bytes,
        mask_base64: str
    ) -> Optional[Dict[str, str]]:
        """
        Extract a transparent RGBA layer from the original image using a mask.
        (CPU Bound task)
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
        
        # Load original image (Directly from bytes now)
        image = Image.open(io.BytesIO(original_image_bytes))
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
    def _process_all_masks(image_bytes: bytes, masks: List[str]) -> List[Dict[str, str]]:
        """
        Helper function to run the loop of layer extraction on a separate thread.
        This prevents the heavy loop from blocking the event loop.
        """
        layers = []
        for idx, mask_base64 in enumerate(masks):
            layer_data = SegmentEverythingService.extract_layer_from_mask(
                original_image_bytes=image_bytes,
                mask_base64=mask_base64
            )
            
            # Skip empty masks
            if layer_data is not None:
                layers.append(layer_data)
        return layers
    


    @staticmethod
    # CHANGED: Added 'async' and accept bytes
    async def segment_everything_old(image_bytes: bytes) -> Dict[str, Any]:
        """
        Main pipeline: Segment all objects in an image.
        Accepts raw image bytes.
        """
        print("Step 1: Calling SAM3 API to create masks...")
        
        
        # # CHANGED: Call with bytes (triggers multipart upload internally)
        masks = await SegmentEverythingService.call_sam3_create_masks(image_bytes)
        

        print(f"Step 2: Processing {len(masks)} masks...")
        
        # CHANGED: Offload the loop to a threadpool because extracting layers is CPU heavy
        layers = await run_in_threadpool(
            SegmentEverythingService._process_all_masks,
            image_bytes,
            masks
        )
        
        print(f"✅ Segmentation Complete! Extracted {len(layers)} layers.")
        
        return {
            "success": True,
            "layers": layers,
            "total_layers": len(layers),
            "message": "Segmentation complete"
        }
    

    
    # @staticmethod
    # # CHANGED: Added 'async' and accept bytes
    # async def segment_everything(image_bytes: bytes, filename:str, filetype:str) -> Dict[str, Any]:
    #     """
    #     Main pipeline: Segment all objects in an image.
    #     Accepts raw image bytes.
    #     """
    #     image_stream = io.BytesIO(image_bytes)
    #     pil_image = Image.open(image_stream).convert("RGB")
    #     rgb_array = np.array(pil_image)
    #     # print(rgb_array)
    #     print("Step 1: Calling SAM3 API to create masks...")
    #     # depth = DepthEstimation()

    #     try:
    #         depth_map = await get_depth_map_async(rgb_array, DEPTH_URL)
            
    #         # Verify result
    #         # print("Depth map range:", depth_map.min(), depth_map.max())
            
    #     except Exception as e:
    #         print(f"⚠️ Depth estimation failed. Traceback below:")
        
    #         traceback.print_exc()
    #     # depth_map = depth.predict(rgb_array)
        
    #     # CHANGED: Call with bytes (triggers multipart upload internally)
    #     masks = await SegmentEverythingService.call_sam3_create_masks_segmentation(image_bytes, filename, filetype)
        
    #     sorted_masks = np.array(masks, dtype= np.float32)[0]
        
        
    #     print(f"Step 2: Processing {len(sorted_masks)} masks...")
        
    #     layers_depth = []
    #     for i in range(len(sorted_masks)):
    #         mask = sorted_masks[i]
    #         if mask.dtype != bool:
    #             mask = mask > 0.5

    #         mask_depth = depth_map[mask]

    #         if len(mask_depth) == 0:
    #             avg_depth = np.inf
    #         else:
    #             avg_depth = np.median(mask_depth)

    #         layers_depth.append((i, avg_depth))

    #     layers_depth.sort(key=lambda x: x[1])

    #     sorted_layers = [sorted_masks[i] for i, _ in layers_depth] 

    #     final_layers=color_layer(rgb_array, sorted_layers)
    #     # return sorted_layers 

    #     # # CHANGED: Offload the loop to a threadpool because extracting layers is CPU heavy
    #     # layers = await run_in_threadpool(
    #     #     SegmentEverythingService._process_all_masks,
    #     #     image_bytes,
    #     #     masks
    #     # )
    #     h, w = rgb_array.shape[:2]
    #     black_layer = np.zeros((h, w, 4), dtype=np.uint8)
    #     black_layer[:, :, 3] = 255   # α = 255 (fully opaque)
    #     final_layers.append(black_layer)

        
    #     base64_layers = []

    #     for layer in final_layers:
    #         # 1. Convert NumPy array to PIL Image
    #         img = Image.fromarray(layer)
            
    #         # 2. Save image to an in-memory buffer
    #         buffered = io.BytesIO()
    #         img.save(buffered, format="PNG")
            
    #         # 3. Encode to Base64 string
    #         img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            
    #         # Optional: Add data URI prefix if your frontend needs it
    #         # img_str = f"data:image/png;base64,{img_str}"
            
    #         base64_layers.append(img_str)
    #     # --------------------------------------------------------

    #     print(f"✅ Segmentation Complete! Extracted {len(final_layers)} layers.")

    #     return {
    #         "success": True,
    #         "layers": base64_layers,  # Now sending the list of base64 strings
    #         "total_layers": len(final_layers),
    #         "message": "Segmentation complete"
    #     }
                # Add code to send as attachments instead of base64

        
        # print(f"✅ Segmentation Complete! Extracted {len(final_layers)} layers.")
        
        # return {
        #     "success": True,
        #     # "layers": final_layers,
        #     "total_layers": len(final_layers),
        #     "message": "Segmentation complete"
        # }
    @staticmethod
    async def segment_everything(image_bytes: bytes, filename: str, filetype: str) -> Dict[str, Any]:
        """
        Main pipeline: Segment all objects in an image.
        Accepts raw image bytes.
        """
        # --- 1. Load Image & Detect Format ---
        image_stream = io.BytesIO(image_bytes)
        
        try:
            # We open first to check the format, then convert to RGB
            temp_img = Image.open(image_stream)
            detected_format = temp_img.format
            pil_image = temp_img.convert("RGB")
            
            # --- 2. Format Conversion Logic (The Fix) ---
            # Define safe formats that don't need conversion
            safe_formats = ["JPEG", "JPG", "PNG"]
            
            # If format is unknown or not in safe list (e.g., AVIF, WEBP, TIFF)
            if detected_format and detected_format.upper() not in safe_formats:
                print(f"🔄 Compatibility: Converting {detected_format} to JPEG...")
                
                # Create a new buffer for the JPEG
                jpeg_buffer = io.BytesIO()
                # Save as high-quality JPEG
                pil_image.save(jpeg_buffer, format="JPEG", quality=95)
                
                # OVERWRITE the input variables with the new JPEG data
                image_bytes = jpeg_buffer.getvalue()
                
                # Fix the filename extension (e.g., 'photo.avif' -> 'photo.jpg')
                if "." in filename:
                    filename = filename.rsplit(".", 1)[0] + ".jpg"
                else:
                    filename = filename + ".jpg"
                    
                filetype = "image/jpeg"
                print(f"✅ Converted to {len(image_bytes)} bytes of JPEG data.")

        except Exception as e:
            print(f"❌ Error loading/converting image: {e}")
            raise ValueError("Invalid image data provided")

        rgb_array = np.array(pil_image)

        # --- 3. Pipeline Execution ---
        print("Step 1: Calling SAM3 API to create masks...")

        try:
            depth_map = await get_depth_map_async(rgb_array, DEPTH_URL)
        except Exception as e:
            print(f"⚠️ Depth estimation failed. Traceback below:")
            traceback.print_exc()
            # Handle failure gracefully if needed (e.g. create dummy depth map)
            # depth_map = np.zeros(rgb_array.shape[:2]) 
        
        # Call with the (potentially converted) JPEG bytes and filename
        masks = await SegmentEverythingService.call_sam3_create_masks_segmentation(
            image_bytes, 
            filename, 
            filetype
        )
        
        # Ensure masks are in the correct format (numpy array)
        # Note: Added safety check if masks comes back nested or empty
        sorted_masks = np.array(masks, dtype=np.float32)
        if sorted_masks.ndim == 4: # Handle standard (1, N, H, W) output from some APIs
             sorted_masks = sorted_masks[0]
        
        print(f"Step 2: Processing {len(sorted_masks)} masks...")
        
        layers_depth = []
        for i in range(len(sorted_masks)):
            mask = sorted_masks[i]
            if mask.dtype != bool:
                mask = mask > 0.5

            mask_depth = depth_map[mask]

            if len(mask_depth) == 0:
                avg_depth = np.inf
            else:
                avg_depth = np.median(mask_depth)

            layers_depth.append((i, avg_depth))

        layers_depth.sort(key=lambda x: x[1])

        sorted_layers = [sorted_masks[i] for i, _ in layers_depth] 

        final_layers = color_layer(rgb_array, sorted_layers)
        
        h, w = rgb_array.shape[:2]
        black_layer = np.zeros((h, w, 4), dtype=np.uint8)
        black_layer[:, :, 3] = 255   # α = 255 (fully opaque)
        final_layers.append(black_layer)
        
        base64_layers = []

        for layer in final_layers:
            # 1. Convert NumPy array to PIL Image
            img = Image.fromarray(layer)
            
            # 2. Save image to an in-memory buffer
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            
            # 3. Encode to Base64 string
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            base64_layers.append(img_str)

        print(f"✅ Segmentation Complete! Extracted {len(final_layers)} layers.")

        return {
            "success": True,
            "layers": base64_layers, 
            "total_layers": len(final_layers),
            "message": "Segmentation complete"
        }