"""
Service layer for style transfer processing
"""
import os
import time
import base64
import httpx  # CHANGED: Replaced requests with httpx
from io import BytesIO
from PIL import Image
# import torch
from app.utils.image_utils import decode_base64_image, encode_image_to_base64, save_image
from app.utils.file_utils import create_timestamped_folder
from app.core.config import settings


# Global variables for models (lazy loading)
device = None
clip_interrogator = None


# def initialize_models():
#      """Initialize all ML models - called on first use"""
#      global device, clip_interrogator
    
#      if device is not None:
#          return  # Already initialized
    
#      print("🔧 Initializing models...")
    
#      # Device selection: CUDA > MPS > CPU
#      if torch.cuda.is_available():
#          device = "cuda"
#          print(f"📱 Using device: {device} (NVIDIA GPU)")
#      elif torch.backends.mps.is_available():
#          device = "mps"
#          print(f"📱 Using device: {device} (Apple Silicon GPU)")
#      else:
#          device = "cpu"
#          print(f"📱 Using device: {device} (CPU)")
    
#      # CLIP Interrogator for style extraction from reference images
#      print("🎨 Loading CLIP Interrogator for style extraction...")
#      try:
#          from clip_interrogator import Config, Interrogator
#          # CLIP Interrogator works best on CPU to avoid dtype issues
#          config = Config(
#              clip_model_name="ViT-L-14/openai",
#              device=device,  # Force CPU for CLIP
#              cache_path="cache"
#          )
#          clip_interrogator = Interrogator(config)
#          print("✅ CLIP Interrogator loaded successfully (running on CPU)")
#      except Exception as e:
#          print(f"⚠️ CLIP Interrogator failed to load: {e}")
#          print("   Style transfer will use simplified mode without CLIP")
#          clip_interrogator = None
    
#      print("✅ Model initialization complete!")


# def call_qwen_api(prompt: str, max_tokens: int = 512) -> str:
#      """Call the Qwen API for text generation."""
#      try:
#          response = requests.post(
#              f'{settings.QWEN_SIMPLE_URL}/generate',
#              json={
#                  "prompt": prompt,
#                  "max_tokens": max_tokens
#              },
#              timeout=30
#          )
#          response.raise_for_status()
#          result = response.json()
#          return result.get("response", "")
#      except Exception as e:
#          print(f"❌ Qwen API call failed: {e}")
#          raise


# def extract_style_with_qwen(raw_style_token: str) -> str:
#      """
#      Extract a compact 1-4 word art style description using Qwen API.
#      """
#      system_role = """
# You extract only the artistic style from text. Output must be exactly 1–2 words, no punctuation, no sentences, no explanations. Ignore characters, objects, actions, scenes, composition, emotions, or story details.
# Your extraction may include any of the following style-transfer categories:
# digital art, watercolor, oil painting, acrylic, pencil sketch, charcoal, pastel, ink wash, anime, manga, cel-shaded, 3D render, photorealistic, cinematic, film noir, vaporwave, synthwave, minimalist, surreal, impressionist, expressionist, vintage, retro, pixel art, low poly, Ghibli, Pixar.
# Choose the closest style based only on the user text. If the style is unclear, output "generic digital".
# Replace STYLE with your 1–2 word answer. Nothing else.
# """

#      user_message = f"Text: {raw_style_token}\nStyle:"
    
#      # Combine system and user message for API
#      full_prompt = f"{system_role}\n\n{user_message}"
    
#      try:
#          # Call Qwen API
#          response = call_qwen_api(full_prompt, max_tokens=8)
        
#          # Clean up response
#          style = response.split("Style:")[-1].strip()
        
#          # Ensure it's 1–4 words max
#          style = " ".join(style.split()[:4])
        
#          return f"make this image in {style} style"
        
#      except Exception as e:
#          print(f"⚠️ Qwen API error, using fallback: {e}")
#          # Fallback: return a simple prompt
#          return f"make this image in {raw_style_token} style"


# def process_image_to_image_transfer(reference_path: str, target_path: str, output_folder: str) -> str:
#      """
#      Process image-to-image style transfer using CLIP Interrogator + Qwen API + Flux API
    
#      Args:
#          reference_path: Path to reference image (style source)
#          target_path: Path to target image (content source)
#          output_folder: Folder to save results
    
#      Returns:
#          Path to the styled result image
#      """
#      print("\n🎨 Image-to-Image Style Transfer")
#      print("-" * 50)
    
#      # Ensure models are loaded
#      initialize_models()
    
#      # Load images
#      reference_img = Image.open(reference_path).convert('RGB')
#      target_img = Image.open(target_path).convert('RGB')
    
#      print(f"Reference image size: {reference_img.size}")
#      print(f"Target image size: {target_img.size}")
    
#      try:
#          # Step 1: Extract style from reference image using CLIP Interrogator
#          print("\n🎨 Step 1: Extracting style from reference image...")
        
#          if clip_interrogator is None:
#              print("   ⚠️ CLIP Interrogator not available, using simplified mode")
#              pure_style_prompt = "apply the artistic style from the reference image"
#          else:
#              # Ensure image is in RGB mode and proper size
#              print("Loaded CLIP Interrogator")
#              if reference_img.size[0] > 1024 or reference_img.size[1] > 1024:
#                  # Resize if too large to avoid memory issues
#                  print("Image too large")
#                  reference_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
#                  print(f"   ℹ️ Resized reference image to: {reference_img.size}")
            
#              print("Interrogator starting")
#              style_prompt_raw = clip_interrogator.interrogate(reference_img)
#              print(f"   ✓ Raw style tokens: {style_prompt_raw}")
            
#              # Step 2: Refine style using Qwen API
#              print("\n🧠 Step 2: Refining style with Qwen API...")
#              pure_style_prompt = extract_style_with_qwen(style_prompt_raw)
#              print(f"   ✓ Refined style prompt: {pure_style_prompt}")
        
#          # Step 3: Apply style using Flux API
#          print("\n🌟 Step 3: Applying style transfer with Flux API...")
        
#          # Flux API endpoint
#          API_URL = f'{settings.FLUX_URL}/generate'
        
#          # Convert target image to base64
#          buffered = BytesIO()
#          target_img.save(buffered, format="PNG")
#          img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
#          # Prepare payload
#          payload = {
#              "image_base64": img_b64,
#              "prompt": pure_style_prompt,
#              "negative_prompt": ""
#          }
#          headers = {"Content-Type": "application/json"}
        
#          print(f"   📡 Calling Flux API with prompt: {pure_style_prompt}")
#          response = requests.post(API_URL, json=payload, headers=headers, timeout=settings.FLUX_API_TIMEOUT)
        
#          if response.status_code == 200:
#              result_json = response.json()
#              edited_img_b64 = result_json.get("image_base64")
            
#              if edited_img_b64:
#                  # Decode base64 to image
#                  img_bytes = base64.b64decode(edited_img_b64)
#                  result_img = Image.open(BytesIO(img_bytes))
                
#                  # Save result
#                  result_path = os.path.join(output_folder, 'styled_result.jpg')
#                  result_img.save(result_path, quality=95)
                
#                  print(f"   ✓ Result saved: {result_path}")
#                  return result_path
#              else:
#                  raise Exception("No 'image_base64' returned from Flux API")
#          else:
#              raise Exception(f"Flux API error {response.status_code}: {response.text}")
            
#      except Exception as e:
#          print(f"   ⚠️ Error during style transfer: {str(e)}")
#          print(f"   ⚠️ Falling back to saving original target image...")
        
#          # Fallback: save target image
#          result_path = os.path.join(output_folder, 'styled_result.jpg')
#          target_img.save(result_path, quality=95)
        
#          print(f"   ✓ Result saved (fallback): {result_path}")
#          return result_path


# CHANGED: Added 'async'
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
        
        # CHANGED: Use httpx.AsyncClient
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
            raise Exception(f"Flux API error {response.status_code}: {response.text}")
            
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
    
    # @staticmethod
    # def transfer_by_image(source_base64: str, target_base64: str) -> dict:
    #      """
    #      Perform style transfer using reference image
        
    #      Args:
    #          source_base64: Base64 encoded source image (content image)
    #          target_base64: Base64 encoded target/reference image (style reference)
            
    #      Returns:
    #          Dictionary containing result image and metadata
    #      """
    #      start_time = time.time()
        
    #      # Create timestamped folder
    #      folder_path, timestamp = create_timestamped_folder(settings.UPLOAD_FOLDER)
    #      print(f"📁 Created folder: {folder_path}")
        
    #      # Decode and save source/target image (content)
    #      print("💾 Saving target/content image...")
    #      target_img = decode_base64_image(source_base64)
    #      target_path = os.path.join(folder_path, 'target.png')
    #      save_image(target_img, target_path)
        
    #      # Decode and save reference image (style source)
    #      print("💾 Saving reference/style image...")
    #      reference_img = decode_base64_image(target_base64)
    #      reference_path = os.path.join(folder_path, 'reference.png')
    #      save_image(reference_img, reference_path)
        
    #      # Process style transfer
    #      print("\n🔄 Starting image-to-image style transfer...")
    #      result_path = process_image_to_image_transfer(
    #          reference_path,  # style source
    #          target_path,     # content image
    #          folder_path
    #      )
        
    #      # Encode result to base64
    #      result_base64 = encode_image_to_base64(result_path)
        
    #      processing_time = round(time.time() - start_time, 2)
        
    #      return {
    #          "success": True,
    #          "result_image": result_base64,
    #          "metadata": {
    #              "mode": "image",
    #              "processing_time": processing_time,
    #              "folder": timestamp
    #          },
    #          "message": f"Style transfer completed successfully in {processing_time}s!"
    #      }
    
    @staticmethod
    # CHANGED: Added 'async'
    async def transfer_by_text(source_base64: str, prompt: str) -> dict:
        """
        Perform style transfer using text prompt (ASYNC)
        """
        start_time = time.time()
        
        # Create timestamped folder
        folder_path, timestamp = create_timestamped_folder(settings.UPLOAD_FOLDER)
        print(f"📁 Created folder: {folder_path}")
        
        # Decode and save source/target image
        print("💾 Saving target image...")
        target_img = decode_base64_image(source_base64)
        target_path = os.path.join(folder_path, 'target.png')
        save_image(target_img, target_path)
        
        print(f"📝 Style prompt: {prompt}")
        
        # Process style transfer
        print("\n🔄 Starting text-to-style transfer...")
        # CHANGED: Added 'await'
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