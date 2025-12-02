"""
Service layer for doodle/sketch processing
S2 Image Pipeline with Qwen3VL API and Flux API
"""
import os
import time
import base64
import requests
from io import BytesIO
from PIL import Image
import numpy as np
import cv2
from typing import Union, Optional, Dict
from dotenv import load_dotenv

from app.core.config import settings

# Load .env file (try current directory and parent directory)
env_loaded = load_dotenv()
if not env_loaded:
    # Try loading from project root
    import pathlib
    project_root = pathlib.Path(__file__).parent.parent.parent
    env_loaded = load_dotenv(dotenv_path=project_root / ".env")

# Load FLUX_URL from .env (same pattern as other services)
FLUX_URL_ENV = os.getenv("FLUX_URL")
if not FLUX_URL_ENV:
    print("⚠️  WARNING: FLUX_URL environment variable is not set.")
    print("   Please ensure FLUX_URL is set in your .env file.")
    print("   The service may not work correctly without this variable.")
    FLUX_URL = None  # Will be handled in call_flux_api
else:
    FLUX_URL = f'{FLUX_URL_ENV}/generate'
    print(f"✓ FLUX_URL loaded from .env: {FLUX_URL_ENV}")


# ============================================================================
# S2 Image Pipeline - Qwen3VL and Flux API Integration
# ============================================================================

def numpy_to_pil_image(image: np.ndarray) -> Image.Image:
    """
    Convert numpy array to PIL Image.
    
    Args:
        image: Image as numpy array (BGR format from OpenCV)
        
    Returns:
        PIL Image in RGB format
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Image must be a numpy array")
    
    if len(image.shape) < 2:
        raise ValueError("Image must be at least 2D")
    
    # Convert numpy array to PIL Image
    if len(image.shape) == 2:
        # Grayscale
        pil_image = Image.fromarray(image, mode='L').convert('RGB')
    elif len(image.shape) == 3:
        if image.shape[2] == 3:
            # BGR to RGB
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        elif image.shape[2] == 4:
            # BGRA to RGBA
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
    else:
        raise ValueError(f"Unsupported image dimensions: {len(image.shape)}")
    
    return pil_image


def call_qwen3vl_generate_upload(
    image1: Union[np.ndarray, str, Image.Image],
    image2: Union[np.ndarray, str, Image.Image],
    system_prompt: str,
    user_prompt: Optional[str] = None,
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    max_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    timeout: Optional[int] = None
) -> dict:
    """
    Make API call to Qwen3VL /generate-upload endpoint with 2 images and system prompt.
    
    Args:
        image1: First input image as numpy array, PIL Image, or file path
        image2: Second input image as numpy array, PIL Image, or file path
        system_prompt: System prompt string
        user_prompt: Optional user prompt string
        api_url: Base API URL (defaults to settings)
        api_key: Optional API key for authentication
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        timeout: Request timeout in seconds
        
    Returns:
        API response as dictionary
    """
    # Use settings if not provided
    if api_url is None:
        api_url = settings.QWEN3VL_API_URL
    if timeout is None:
        timeout = settings.QWEN3VL_TIMEOUT
    
    # Construct full endpoint URL
    endpoint = f"{api_url.rstrip('/')}{settings.QWEN3VL_API_ENDPOINT}"
    
    # Convert image1 to PIL Image if needed
    if isinstance(image1, np.ndarray):
        pil_image1 = numpy_to_pil_image(image1)
    elif isinstance(image1, str):
        pil_image1 = Image.open(image1).convert('RGB')
    elif isinstance(image1, Image.Image):
        pil_image1 = image1.convert('RGB')
    else:
        raise ValueError("image1 must be numpy array, PIL Image, or file path")
    
    # Convert image2 to PIL Image if needed
    if isinstance(image2, np.ndarray):
        pil_image2 = numpy_to_pil_image(image2)
    elif isinstance(image2, str):
        pil_image2 = Image.open(image2).convert('RGB')
    elif isinstance(image2, Image.Image):
        pil_image2 = image2.convert('RGB')
    else:
        raise ValueError("image2 must be numpy array, PIL Image, or file path")
    
    # Convert PIL Images to bytes for file upload
    buffer1 = BytesIO()
    pil_image1.save(buffer1, format='PNG')
    image1_bytes = buffer1.getvalue()
    
    buffer2 = BytesIO()
    pil_image2.save(buffer2, format='PNG')
    image2_bytes = buffer2.getvalue()
    
    # Combine system and user prompts
    if user_prompt:
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
    else:
        full_prompt = system_prompt
    
    # Prepare multipart/form-data payload
    files = [
        ('images', ('image1.png', image1_bytes, 'image/png')),
        ('images', ('image2.png', image2_bytes, 'image/png'))
    ]
    
    # Form data fields
    data = {
        'prompt': full_prompt
    }
    
    # Optional parameters
    if max_tokens:
        data['max_tokens'] = str(max_tokens)
    if temperature is not None:
        data['temperature'] = str(temperature)
    if top_p is not None:
        data['top_p'] = str(top_p)
    
    # Prepare headers
    headers = {}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'
    
    start_time = time.time()
    
    try:
        response = requests.post(
            endpoint,
            files=files,
            data=data,
            headers=headers,
            timeout=timeout
        )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code != 200:
            error_msg = f"Qwen3VL API returned status {response.status_code}"
            try:
                error_detail = response.json()
                if isinstance(error_detail, dict) and "detail" in error_detail:
                    error_msg += f": {error_detail['detail']}"
                elif isinstance(error_detail, dict) and "message" in error_detail:
                    error_msg += f": {error_detail['message']}"
                else:
                    error_msg += f": {str(error_detail)[:500]}"
            except:
                error_msg += f": {response.text[:500]}"
            
            print(f"[Qwen3VL API] Request failed after {elapsed_time:.2f} seconds")
            raise RuntimeError(error_msg)
        
        result = response.json()
        
        if isinstance(result, dict):
            result['_timing'] = {
                'elapsed_time_seconds': elapsed_time,
                'elapsed_time_formatted': f"{elapsed_time:.2f}s"
            }
        
        print(f"[Qwen3VL API] Request completed in {elapsed_time:.2f} seconds")
        return result
        
    except requests.exceptions.Timeout:
        elapsed_time = time.time() - start_time if 'start_time' in locals() else 0
        print(f"[Qwen3VL API] Request timed out after {elapsed_time:.2f} seconds")
        raise RuntimeError("Qwen3VL API request timed out")
    except requests.exceptions.RequestException as e:
        elapsed_time = time.time() - start_time if 'start_time' in locals() else 0
        print(f"[Qwen3VL API] Request failed after {elapsed_time:.2f} seconds: {e}")
        raise RuntimeError(f"Qwen3VL API request failed: {e}")
    except RuntimeError:
        raise
    except Exception as e:
        elapsed_time = time.time() - start_time if 'start_time' in locals() else 0
        print(f"[Qwen3VL API] Unexpected error after {elapsed_time:.2f} seconds: {e}")
        raise RuntimeError(f"Failed to call Qwen3VL API: {e}")


def call_flux_api(
    image: Union[np.ndarray, str, Image.Image],
    prompt: str,
    system_prompt: Optional[str] = None,
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    num_inference_steps: int = 10,
    guidance_scale: float = 4.0,
    seed: int = 42,
    timeout: Optional[int] = None
) -> np.ndarray:
    """
    Make API call to FLUX API with input image and prompt for inpainting.
    
    Args:
        image: Input image as numpy array, PIL Image, or file path
        prompt: User prompt/inpainting command
        system_prompt: Optional system prompt
        api_url: Full API endpoint URL (defaults to FLUX_URL from .env)
        api_key: Optional API key for authentication
        num_inference_steps: Number of inference steps
        guidance_scale: Guidance scale for generation
        seed: Random seed for reproducibility
        timeout: Request timeout in seconds
        
    Returns:
        Generated image as numpy array (BGR format)
    """
    # Use FLUX_URL from .env if not provided
    if api_url is None:
        if FLUX_URL is None:
            raise ValueError(
                "FLUX_URL is not configured. Please set FLUX_URL in your .env file. "
                "Example: FLUX_URL=https://your-flux-api-url.modal.run"
            )
        api_url = FLUX_URL
    if timeout is None:
        timeout = settings.FLUX_API_TIMEOUT
    
    # Convert image to PIL Image if needed
    if isinstance(image, np.ndarray):
        pil_image = numpy_to_pil_image(image)
    elif isinstance(image, str):
        pil_image = Image.open(image).convert('RGB')
    elif isinstance(image, Image.Image):
        pil_image = image.convert('RGB')
    else:
        raise ValueError("image must be numpy array, PIL Image, or file path")
    
    # Validate prompt
    if not prompt or len(prompt.strip()) == 0:
        raise ValueError("Prompt cannot be empty")
    
    # Combine system and user prompts if system prompt is provided
    if system_prompt:
        full_prompt = f"{system_prompt}\n\n{prompt}"
    else:
        full_prompt = prompt
    
    # Convert PIL Image to base64
    buffer = BytesIO()
    pil_image.save(buffer, format='PNG')
    image_bytes = buffer.getvalue()
    image_base64 = base64.b64encode(image_bytes).decode('utf-8')
    
    # Prepare API request headers
    headers = {
        "Content-Type": "application/json"
    }
    
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    
    # Prepare payload
    payload = {
        "prompt": full_prompt,
        "num_inference_steps": int(num_inference_steps),
        "guidance_scale": float(guidance_scale),
        "seed": int(seed),
        "images_base64": [image_base64]
    }
    
    start_time = time.time()
    
    try:
        response = requests.post(
            api_url,
            json=payload,
            headers=headers,
            timeout=timeout
        )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code != 200:
            error_msg = f"FLUX API returned status {response.status_code}"
            try:
                error_detail = response.json()
                if isinstance(error_detail, dict) and "detail" in error_detail:
                    error_msg += f": {error_detail['detail']}"
                elif isinstance(error_detail, dict) and "message" in error_detail:
                    error_msg += f": {error_detail['message']}"
                else:
                    error_msg += f": {str(error_detail)[:500]}"
            except:
                error_msg += f": {response.text[:500]}"
            
            print(f"[FLUX API] Request failed after {elapsed_time:.2f} seconds")
            raise RuntimeError(error_msg)
        
        result = response.json()
        
        # Extract generated image from response
        img_array = None
        
        # Handle case where response is a direct string (base64 image)
        if isinstance(result, str):
            try:
                img_data = base64.b64decode(result)
                img = Image.open(BytesIO(img_data))
                img_array = np.array(img)
            except Exception as e:
                raise ValueError(f"Failed to decode base64 image from string response: {e}")
        
        # Handle case where response is a JSON object
        elif isinstance(result, dict):
            if "image" in result:
                img_data = base64.b64decode(result["image"])
                img = Image.open(BytesIO(img_data))
                img_array = np.array(img)
            elif "images" in result and len(result["images"]) > 0:
                img_data = base64.b64decode(result["images"][0])
                img = Image.open(BytesIO(img_data))
                img_array = np.array(img)
            elif "images_base64" in result and len(result["images_base64"]) > 0:
                img_data = base64.b64decode(result["images_base64"][0])
                img = Image.open(BytesIO(img_data))
                img_array = np.array(img)
            else:
                # Try to find any base64 image field
                for key, value in result.items():
                    if isinstance(value, str) and len(value) > 100:
                        try:
                            img_data = base64.b64decode(value)
                            img = Image.open(BytesIO(img_data))
                            img_array = np.array(img)
                            break
                        except:
                            continue
        
        if img_array is None:
            raise ValueError(f"Could not find image in API response. Response type: {type(result)}, Response: {str(result)[:200]}")
        
        # Convert RGB to BGR for consistency with OpenCV
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        print(f"[FLUX API] Request completed in {elapsed_time:.2f} seconds")
        return img_array
        
    except requests.exceptions.Timeout:
        elapsed_time = time.time() - start_time if 'start_time' in locals() else 0
        print(f"[FLUX API] Request timed out after {elapsed_time:.2f} seconds (timeout: {timeout}s)")
        raise RuntimeError(f"FLUX API request timed out (timeout: {timeout}s)")
    except requests.exceptions.RequestException as e:
        elapsed_time = time.time() - start_time if 'start_time' in locals() else 0
        print(f"[FLUX API] Request failed after {elapsed_time:.2f} seconds: {e}")
        raise RuntimeError(f"FLUX API request failed: {e}")
    except ValueError as e:
        elapsed_time = time.time() - start_time if 'start_time' in locals() else 0
        print(f"[FLUX API] Validation/parsing error after {elapsed_time:.2f} seconds: {e}")
        raise
    except RuntimeError:
        raise
    except Exception as e:
        elapsed_time = time.time() - start_time if 'start_time' in locals() else 0
        print(f"[FLUX API] Unexpected error after {elapsed_time:.2f} seconds: {e}")
        raise RuntimeError(f"Failed to process FLUX API response: {e}")


class S2Pipeline:
    """Main pipeline for sketch processing with Qwen3VL and Flux."""
    
    def __init__(self):
        """Initialize the pipeline."""
        pass
    
    def process_sketch(
        self,
        doodle_image: np.ndarray,
        sketched_image: np.ndarray,
        image_context: Optional[str] = None
    ) -> Dict:
        """
        Process sketch through the complete pipeline.
        
        Flow:
        1. Extract sketch intent from both images using Qwen3VL 8B API
           - Sends both doodle_image and sketched_image to Qwen3VL for better context
        2. Generate final image with Flux inpainting (sketched image + sketch intent)
        
        Args:
            doodle_image: Doodle/sketch image (black strokes on white background) - sent to Qwen3VL
            sketched_image: Combined sketched image (original + sketch) - sent to both Qwen3VL and Flux
            image_context: Optional context about the original image (for Flux prompt)
            
        Returns:
            Dictionary containing:
                - inpainting_command: Extracted inpainting command from Qwen3VL
                - final_image: Generated image from Flux (numpy array)
        """
        # Validate inputs
        if doodle_image is None or sketched_image is None:
            raise ValueError("doodle_image and sketched_image are required")
        
        if not isinstance(doodle_image, np.ndarray) or not isinstance(sketched_image, np.ndarray):
            raise TypeError("doodle_image and sketched_image must be numpy arrays")
        
        if len(doodle_image.shape) < 2 or len(sketched_image.shape) < 2:
            raise ValueError("Images must be at least 2D arrays")
        
        # Step 1: Get inpainting command from Qwen3VL 8B API
        try:
            system_prompt = """You are an expert at analyzing images and generating precise inpainting commands for image editing.  Your task is to analyze the images and generate a clear, direct inpainting command.  RULES: - Look at both images carefully - Identify what object is being drawn or sketched - Generate a command in this exact format: "Replace the sketched region in this with {object_name} without changing anything else in the image" - Use the actual object name you identify (e.g., airplane, apple, car, dog) - Return ONLY the command, nothing else - No explanations, no extra text  EXAMPLES: - If sketch is an airplane → "Replace the sketched region in this with airplane without changing anything else in the image" - If sketch is an apple → "Replace the sketched region in this with apple without changing anything else in the image" - If sketch is a car → "Replace the sketched region in this with car without changing anything else in the image"  Return ONLY the command in the format above."""
            
            user_prompt = "What object do you see in these images?"
            
            # Call Qwen3VL API
            result = call_qwen3vl_generate_upload(
                image1=doodle_image,
                image2=sketched_image,
                system_prompt=system_prompt,
                user_prompt=user_prompt
            )
            
            # Extract inpainting command from response
            if isinstance(result, dict):
                inpainting_command = (
                    result.get("text") or 
                    result.get("content") or 
                    result.get("response") or 
                    result.get("output") or
                    str(result)
                )
            else:
                inpainting_command = str(result)
            
            # Clean up the command
            inpainting_command = inpainting_command.strip()
            print(f"[Pipeline] Generated inpainting command: {inpainting_command}")
        except Exception as e:
            print(f"[Pipeline] Qwen3VL command generation failed: {e}")
            # Fallback to default command
            inpainting_command = "Replace the sketched region in this with object without changing anything else in the image"
            print(f"[Pipeline] Using fallback inpainting command: {inpainting_command}")
        
        if not inpainting_command or len(inpainting_command.strip()) == 0:
            raise RuntimeError("Failed to generate inpainting command")
        
        # Step 2: Generate final image with Flux inpainting
        try:
            flux_system_prompt = """You generate precise image inpainting instructions.
Your ONLY task is to produce ONE short, direct command for an inpainting model.
STRICT RULES:
- Modify ONLY the region where the user has sketched.
- Insert or replace content ONLY inside the sketched area.
- Keep all other parts of the original image unchanged.
- Follow the user's inpainting command exactly.
- No explanations, no extra wording, no quotes.
- Output must be a single clean inpainting command.
- Don't change the aspect ratio and the dimensions.
- Don't add any other text or comments.
- Don't alter the original image context.
- Don't alter the image overall keep the originality of the image and then just add the object in the place of the sketched region."""
            
            # Call FLUX API
            final_image = call_flux_api(
                image=sketched_image,
                prompt=inpainting_command,
                system_prompt=flux_system_prompt,
                num_inference_steps=10,
                guidance_scale=4.0,
                seed=42
            )
            
            # Validate final image
            if final_image is None or not isinstance(final_image, np.ndarray):
                raise RuntimeError("Flux generator returned invalid image")
            
        except Exception as e:
            error_msg = str(e)
            if "status 500" in error_msg or "device" in error_msg.lower():
                print(f"[Pipeline] Flux API server error: {error_msg[:200]}")
                print(f"[Pipeline] Using sketched_image as fallback (Flux API unavailable)")
            else:
                print(f"[Pipeline] Flux API error: {error_msg[:200]}")
                print(f"[Pipeline] Using sketched_image as fallback")
            
            # Return sketched/composite image as fallback if Flux API fails
            final_image = sketched_image.copy()
        
        # Prepare result
        result = {
            "inpainting_command": inpainting_command,
            "final_image": final_image
        }
        
        # Add image_context if provided
        if image_context:
            result["image_context"] = image_context
        
        return result


class DoodleService:
    """Service class for doodle processing operations using S2 Image Pipeline"""
    
    @staticmethod
    def process_doodle(
        doodle_file_bytes: bytes,
        sketched_file_bytes: bytes,
        image_context: Optional[str] = None
    ) -> dict:
        """
        Process sketch through the S2 Image Pipeline.
        
        Uses Qwen3VL 8B API for sketch intent extraction and Flux API for inpainting.
        
        Args:
            doodle_file_bytes: Doodle/sketch image file bytes (black strokes on white background)
            sketched_file_bytes: Combined sketched image file bytes (original + sketch)
            image_context: Optional context about the original image
            
        Returns:
            Dictionary containing result image and metadata
        """
        start_time = time.time()
        
        try:
            # Convert file bytes to PIL Images
            doodle_img = Image.open(BytesIO(doodle_file_bytes)).convert('RGB')
            sketched_img = Image.open(BytesIO(sketched_file_bytes)).convert('RGB')
            
            # Convert PIL Images to numpy arrays (BGR format for OpenCV)
            doodle_array = np.array(doodle_img)
            if len(doodle_array.shape) == 3 and doodle_array.shape[2] == 3:
                doodle_array = cv2.cvtColor(doodle_array, cv2.COLOR_RGB2BGR)
            
            sketched_array = np.array(sketched_img)
            if len(sketched_array.shape) == 3 and sketched_array.shape[2] == 3:
                sketched_array = cv2.cvtColor(sketched_array, cv2.COLOR_RGB2BGR)
            
            # Process through S2 pipeline
            pipeline = S2Pipeline()
            result = pipeline.process_sketch(
                doodle_image=doodle_array,
                sketched_image=sketched_array,
                image_context=image_context
            )
            
            # Convert final image (numpy array) to base64
            final_image = result["final_image"]
            if isinstance(final_image, np.ndarray):
                # Convert BGR to RGB for PIL
                if len(final_image.shape) == 3 and final_image.shape[2] == 3:
                    final_image_rgb = cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB)
                else:
                    final_image_rgb = final_image
                
                # Convert to PIL Image
                pil_image = Image.fromarray(final_image_rgb)
                
                # Save to bytes and encode
                buffer = BytesIO()
                pil_image.save(buffer, format='PNG')
                final_image_bytes = buffer.getvalue()
                final_image_base64 = base64.b64encode(final_image_bytes).decode('utf-8')
            else:
                raise ValueError("Final image is not a numpy array")
            
            processing_time = round(time.time() - start_time, 2)
            
            response = {
                "success": True,
                "result_image": final_image_base64,
                "inpainting_command": result.get("inpainting_command", ""),
                "metadata": {
                    "processing_time": processing_time,
                    "inpainting_command": result.get("inpainting_command", "")
                },
                "message": f"Doodle processing completed successfully in {processing_time}s!"
            }
            
            if image_context:
                response["metadata"]["image_context"] = image_context
            
            return response
            
        except Exception as e:
            processing_time = round(time.time() - start_time, 2)
            print(f"[Doodle Service] Error: {e}")
            import traceback
            traceback.print_exc()
            raise
