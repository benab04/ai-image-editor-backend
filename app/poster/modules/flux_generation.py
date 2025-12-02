import logging
import requests
import json
import io
import base64
from typing import Dict, Any
import os

from app.poster.pipeline.state import PipelineState
from app.poster.pipeline.config import MODAL_FLUX_URL

logger = logging.getLogger(__name__)


def generate_image_with_flux(image_base64: str, prompt_json: Dict[str, Any], seed: int = None) -> str:
    try:
        print("  📡 Calling Modal Flux-2 API (this may take 2-5 minutes)...")
        logger.info("Calling Modal Flux-2 API...")
        
        # Use input image
        images_list = [image_base64]
        
        # Construct payload exactly as requested
        payload = {
            "prompt": json.dumps(prompt_json),
            "num_inference_steps": 10,
            "guidance_scale": 2.5,
            "images_base64": images_list
        }
        
        if seed is not None:
            payload["seed"] = seed
            
        response = requests.post(
            f'{MODAL_FLUX_URL}/generate',
            json=payload,
            headers={'Content-Type': 'application/json'},
            timeout=300
        )
        
        if response.status_code != 200:
            logger.error(f"Flux API error response: {response.text[:500]}")
            print(f"❌ Flux API Error ({response.status_code}): {response.text[:200]}")
        
        response.raise_for_status()
        result = response.json()
        
        if "image_base64" in result:
            image_base64 = result["image_base64"]
        elif "image" in result:
            image_base64 = result["image"]
        elif "data" in result and isinstance(result["data"], dict):
            if "image_base64" in result["data"]:
                image_base64 = result["data"]["image_base64"]
            elif "image" in result["data"]:
                image_base64 = result["data"]["image"]
            else:
                raise ValueError(f"Response missing 'image_base64' field. Available keys in 'data': {list(result['data'].keys())}")
        else:
            raise ValueError(f"Response missing 'image_base64' field. Available keys: {list(result.keys())}")
        
        print(f"  ✓ Flux-2 image generated. Size: {len(image_base64)} characters (base64)")
        return image_base64
        
    except Exception as e:
        logger.error(f"Error generating image with Flux: {e}")
        raise RuntimeError(f"Error generating image with Flux: {e}") from e


def flux_node(step_name: str, input_image_key: str):
    def _node(state: PipelineState) -> Dict[str, Any]:
        try:
            step_num = step_name.replace("step", "")
            print(f"\n🎨 FLUX STEP {step_num.upper()}: Generating image (this may take 2-5 minutes)...")
            logger.info(f"=== Starting Flux Step {step_name} ===")
            
            input_image = state[input_image_key]
            prompt_key = f"prompt_{step_name}"
            prompt = state[prompt_key]
            
            if not input_image or not prompt:
                raise ValueError(f"Missing input image or prompt for {step_name}")
            
            if isinstance(prompt, str):
                try:
                    prompt_json = json.loads(prompt)
                except json.JSONDecodeError:
                    logger.error(f"Prompt is not valid JSON: {prompt[:200]}")
                    raise ValueError(f"Prompt must be valid JSON")
            else:
                prompt_json = prompt
            
            seed = int(step_num) * 1000 if step_num.isdigit() else None
            generated_image = generate_image_with_flux(input_image, prompt_json, seed=seed)
            
            # === NEW: save only as file and return path ===
            image_store_dir = "/data/image_store"
            os.makedirs(image_store_dir, exist_ok=True)
            session_id = state.get("session_id", "unknown")
            file_id = f"{session_id}_{step_name}"
            file_path = os.path.join(image_store_dir, f"{file_id}.bin")
            with open(file_path, "wb") as f:
                f.write(base64.b64decode(generated_image))
            print(f"🎨 ✓ Flux Step {step_name} completed - Image saved to {file_path}\n")
            return {f"generated_image_path_{step_name}": f"FILE_REF:{file_path}"}
            
        except Exception as e:
            logger.error(f"Error in flux_node {step_name}: {e}")
            raise RuntimeError(f"Error in flux_node {step_name}: {e}") from e
    
    return _node

