"""
Service layer for doodle/sketch processing
Uses BLIP for image understanding + Qwen for prompt generation + Flux API for inpainting
"""
import os
import time
import base64
import requests
from io import BytesIO
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration, AutoModelForCausalLM, AutoTokenizer

from app.utils.image_utils import decode_base64_image, encode_image_to_base64, save_image
from app.utils.file_utils import create_timestamped_folder
from app.core.config import settings


# Global variables for models (lazy loading)
_device = None
_qwen_model = None
_qwen_tokenizer = None
_blip_processor = None
_blip_model = None


def get_device():
    """Get the current device"""
    global _device
    return _device


def initialize_doodle_models():
    """Initialize models required for doodle processing (BLIP + Qwen)"""
    global _device, _qwen_model, _qwen_tokenizer, _blip_processor, _blip_model
    
    if _device is not None:
        return  # Already initialized
    
    print("🔧 Initializing doodle processing models...")
    
    # Device selection: CUDA > MPS > CPU
    if torch.cuda.is_available():
        _device = "cuda"
        print(f"📱 Using device: {_device} (NVIDIA GPU)")
    elif torch.backends.mps.is_available():
        _device = "mps"
        print(f"📱 Using device: {_device} (Apple Silicon GPU)")
    else:
        _device = "cpu"
        print(f"📱 Using device: {_device} (CPU)")
    
    # BLIP for context caption and sketch interpretation
    print("🖼️ Loading BLIP model...")
    try:
        _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
        _blip_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-large"
        ).to(_device)
        print("✅ BLIP model loaded successfully")
    except Exception as e:
        print(f"⚠️ BLIP model failed to load: {e}")
        _blip_processor = None
        _blip_model = None
    
    # Qwen for prompt generation
    print("🧠 Loading Qwen model for doodle prompts...")
    try:
        model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        _qwen_model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto"
        )
        _qwen_tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("✅ Qwen model loaded successfully")
    except Exception as e:
        print(f"⚠️ Qwen model failed to load: {e}")
        print("   Doodle processing will use fallback prompts")
        _qwen_model = None
        _qwen_tokenizer = None
    
    print("✅ Doodle model initialization complete!")


def get_blip_caption(image: Image.Image, prompt_prefix: str = "") -> str:
    """
    Get caption from BLIP model for an image
    
    Args:
        image: PIL Image to caption
        prompt_prefix: Optional prefix for conditional captioning
        
    Returns:
        Generated caption string
    """
    if _blip_processor is None or _blip_model is None:
        return "a scene" if not prompt_prefix else "a sketch"
    
    inputs = _blip_processor(image, return_tensors="pt").to(_device)
    out = _blip_model.generate(**inputs, max_new_tokens=50)
    caption = _blip_processor.decode(out[0], skip_special_tokens=True)
    return caption


def generate_inpainting_prompt(context_caption: str, intent_caption: str) -> str:
    """
    Generate inpainting prompt using Qwen based on context and intent
    
    Args:
        context_caption: Caption describing the original image
        intent_caption: Caption describing what the sketch represents
        
    Returns:
        Generated prompt for Flux inpainting
    """
    if _qwen_model is None or _qwen_tokenizer is None:
        return f"Add {intent_caption} to the image naturally"
    
    system_msg = (
        "You are a precise vision prompt generator for image inpainting. "
        "The user has drawn a simple sketch/doodle on an image. "
        "Given the original image context and what the sketch represents, generate ONE short, clear command "
        "for the inpainting model. The sketch indicates what should be added or modified in that area. "
        "Do NOT explain. Do NOT add introductions. "
        "Output format: \"Add <object/element> to the <location>, <style/details>.\"\n"
        "Example: \"Add a bright sun to the sky, with rays spreading outward.\""
    )
    
    user_msg = (
        f"Original image shows: {context_caption}\n"
        f"User's sketch represents: {intent_caption}\n"
        f"Task: Generate a prompt to add the sketched element to the image naturally."
    )
    
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg}
    ]
    
    text = _qwen_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _qwen_tokenizer([text], return_tensors="pt").to(_qwen_model.device)
    
    outputs = _qwen_model.generate(**inputs, max_new_tokens=60, temperature=0.3, do_sample=False)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, outputs)]
    prompt = _qwen_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    
    return prompt


def process_doodle_with_flux(
    original_path: str, 
    sketch_path: str, 
    combined_path: str, 
    folder_path: str
) -> tuple[str, dict]:
    """
    Process images through the ML pipeline and generate final result
    Uses BLIP for understanding + Qwen for prompt generation + Flux API for inpainting
    
    Args:
        original_path: Path to original image
        sketch_path: Path to sketch/doodle image
        combined_path: Path to composite (original + sketch) image
        folder_path: Folder where files are saved
    
    Returns:
        Tuple of (result_path, metadata)
    """
    print("\n" + "="*50)
    print("🚀 Starting doodle processing pipeline...")
    print("="*50)
    
    # Initialize models if needed
    initialize_doodle_models()
    
    # Load images
    print(f"\n📂 Loading images...")
    print(f"   Original: {original_path}")
    print(f"   Sketch: {sketch_path}")
    print(f"   Combined: {combined_path}")
    
    original_image = Image.open(original_path).convert("RGB")
    sketch_image = Image.open(sketch_path).convert("RGB")
    
    print(f"Original image size: {original_image.size}")
    print(f"Sketch image size: {sketch_image.size}")
    
    # Step 1: Get context caption from original image using BLIP
    print("\n🧠 Step 1: Analyzing original image context with BLIP...")
    context_caption = get_blip_caption(original_image)
    print(f"   ✓ Image Context: {context_caption}")
    
    # Step 2: Get sketch intent using BLIP
    print("\n🎨 Step 2: Interpreting sketch intent with BLIP...")
    intent_caption = get_blip_caption(sketch_image)
    print(f"   ✓ Sketch Intent: {intent_caption}")
    
    # Step 3: Generate prompt using Qwen
    print("\n🤖 Step 3: Generating inpainting prompt with Qwen...")
    final_flux_prompt = generate_inpainting_prompt(context_caption, intent_caption)
    print(f"   ✓ Generated Prompt: {final_flux_prompt}")
    
    # Step 4: Run FLUX inpainting using hosted API
    print("\n🌟 Step 4: Running FLUX.1-Kontext inpainting...")
    print("   (This may take a few moments...)")
    
    try:
        # Flux API endpoint
        API_URL = f'{settings.FLUX_API_URL}/generate'
        
        # Convert original image to base64 (we use original, not combined)
        buffered = BytesIO()
        original_image.save(buffered, format="PNG")
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        # Prepare payload
        payload = {
            "image_base64": img_b64,
            "prompt": final_flux_prompt,
            "negative_prompt": ""
        }
        headers = {"Content-Type": "application/json"}
        
        print(f"   📡 Calling Flux API with prompt: {final_flux_prompt}")
        response = requests.post(API_URL, json=payload, headers=headers, timeout=120)
        
        if response.status_code == 200:
            result_json = response.json()
            result_img_b64 = result_json.get("image_base64")
            
            if result_img_b64:
                # Decode base64 to image
                img_bytes = base64.b64decode(result_img_b64)
                result_img = Image.open(BytesIO(img_bytes))
                
                # Save result
                result_path = os.path.join(folder_path, 'final_result.jpg')
                result_img.save(result_path, quality=95)
                
                print(f"   ✓ Result saved: {result_path}")
            else:
                raise Exception("No 'image_base64' returned from Flux API")
        else:
            raise Exception(f"Flux API error {response.status_code}: {response.text}")
            
    except Exception as e:
        print(f"   ⚠️ Flux API error: {str(e)}")
        print(f"   ⚠️ Falling back to saving composite image...")
        
        # Fallback: save composite image
        result_path = os.path.join(folder_path, 'final_result.jpg')
        combined_img = Image.open(combined_path)
        combined_img.save(result_path, quality=95)
        
        print(f"   ✓ Result saved (fallback): {result_path}")
    
    print("\n" + "="*50)
    print("✅ Processing complete!")
    print("="*50 + "\n")
    
    metadata = {
        'context': context_caption,
        'intent': intent_caption,
        'prompt': final_flux_prompt
    }
    
    return result_path, metadata


class DoodleService:
    """Service class for doodle processing operations"""
    
    @staticmethod
    def process_doodle(
        original_base64: str,
        doodle_base64: str,
        composite_base64: str
    ) -> dict:
        """
        Process doodle/sketch overlay on an image
        
        Args:
            original_base64: Base64 encoded original image
            doodle_base64: Base64 encoded doodle/sketch image
            composite_base64: Base64 encoded composite (original + doodle)
            
        Returns:
            Dictionary containing result image and metadata
        """
        start_time = time.time()
        
        # Create timestamped folder
        folder_path, timestamp = create_timestamped_folder(settings.UPLOAD_FOLDER)
        print(f"📁 Created folder: {folder_path}")
        
        # Decode and save original image
        print("💾 Saving original image...")
        original_img = decode_base64_image(original_base64)
        original_path = os.path.join(folder_path, 'original.png')
        save_image(original_img, original_path)
        
        # Decode and save doodle image
        print("💾 Saving doodle image...")
        doodle_img = decode_base64_image(doodle_base64)
        doodle_path = os.path.join(folder_path, 'doodle.png')
        save_image(doodle_img, doodle_path)
        
        # Decode and save composite image
        print("💾 Saving composite image...")
        composite_img = decode_base64_image(composite_base64)
        composite_path = os.path.join(folder_path, 'composite.png')
        save_image(composite_img, composite_path)
        
        # Process through ML pipeline
        print("\n🔄 Starting ML pipeline...")
        result_path, metadata = process_doodle_with_flux(
            original_path,
            doodle_path,
            composite_path,
            folder_path
        )
        
        # Encode result to base64
        result_base64 = encode_image_to_base64(result_path)
        
        processing_time = round(time.time() - start_time, 2)
        
        return {
            "success": True,
            "result_image": result_base64,
            "metadata": {
                "context": metadata['context'],
                "intent": metadata['intent'],
                "prompt": metadata['prompt'],
                "processing_time": processing_time,
                "folder": timestamp
            },
            "message": f"Doodle processing completed successfully in {processing_time}s!"
        }

