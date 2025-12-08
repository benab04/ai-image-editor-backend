import time
import base64
import json
import re
from pathlib import Path
from typing import Optional, Dict
import requests
import os
from dotenv import load_dotenv
from fastapi import APIRouter, UploadFile, File, Form # Added File, Form, UploadFile

# ============================================================
# CONSTANT API URLs
# ============================================================

QWEN3VL_API_URL = f'{os.getenv("QWEN_VL_4B_URL")}/generate'
FLUX_API_URL    = f'{os.getenv("FLUX_URL")}/generate'

router = APIRouter(
    prefix="/api/v1/replicate",
    tags=["Replicate"],
    responses={404: {"description": "Not found"}},
)


# ============================================================
# PIPELINE CLASS
# ============================================================

class ImageEditingPipeline:
    """Main orchestrator: accepts image bytes, calls Qwen single-call, then Flux."""

    def __init__(self):
        self.qwen_api_endpoint = QWEN3VL_API_URL
        self.flux_api_endpoint = FLUX_API_URL
        self.session = requests.Session()

        # Load system prompts + attribute schema
        self.vlm_system_prompt = self._load_txt("app/prompts-replicate/vlm_prompt.txt")
        self.llm_system_prompt = self._load_txt("app/prompts-replicate/llm_prompt.txt")
        self.attribute_schema = self._load_json("app/prompts-replicate/attribute_schema.json")

    # ============================================================
    # File Loaders (For text/json config only)
    # ============================================================

    def _load_txt(self, path: str) -> str:
        return Path(path).read_text(encoding="utf-8").strip()
    def _load_json(self, path: str) -> dict:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    # ============================================================
    # Helpers
    # ============================================================

    def _extract_clean_content(self, raw_response: str) -> str:
        if not raw_response:
            return ""
        return raw_response.strip().replace("```json", "").replace("```", "")

    def _try_parse_json(self, text: str) -> Optional[Dict]:
        try:
            return json.loads(text)
        except:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except:
                    return None
            return None

    def save_image(self, img_b64: str, prefix: str = "output") -> str:
        """Save base64 image locally into output folder with timestamped name."""
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)

        ts = int(time.time())
        filename = f"{prefix}_{ts}.jpg"
        filepath = output_dir / filename

        filepath.write_bytes(base64.b64decode(img_b64))
        print(f"[✓] Image saved at: {filepath}")

        return str(filepath)

    # ============================================================
    # 1. QWEN SINGLE CALL  (Accepts BYTES now)
    # ============================================================

    def _qwen_single_call(self, reference_image_bytes: bytes, user_prompt: str) -> Dict:

        t0 = time.time()

        combined_system_prompt = f"""
{self.vlm_system_prompt}

{self.llm_system_prompt}

ATTRIBUTE SCHEMA:
{json.dumps(self.attribute_schema, indent=2)}

FINAL OUTPUT FORMAT (STRICT JSON):
{{
  "full_attributes": {{}},
  "selected_attributes": {{}},
  "flux_prompt": ""
}}
"""

        final_prompt = f"""
{combined_system_prompt}

USER REQUEST:
{user_prompt}

Return ONLY VALID JSON. No Markdown. No text outside JSON.
"""

        # Multipart form-data: data + file
        data = {
            "prompt": final_prompt,
            "max_tokens": "2048",
            "parse_json": "false"
        }

        # Send the bytes directly
        files = {
            "images": ("reference.jpg", reference_image_bytes, "image/jpeg")
        }

        resp = self.session.post(
            self.qwen_api_endpoint,
            data=data,
            files=files,
            timeout=180
        )

        if resp.status_code != 200:
            raise RuntimeError(f"Qwen error {resp.status_code}: {resp.text}")

        # Qwen returns JSON STRING inside "content"
        json_resp = resp.json()
        raw_text = (
            json_resp.get("answer")      # correct field
            or json_resp.get("response")  # fallback
            or ""
        )

        print("RAW_TEXT_EXTRACTED:", raw_text[:150])

        cleaned = self._extract_clean_content(raw_text)
        parsed = self._try_parse_json(cleaned)

        if not parsed:
            raise RuntimeError(f"Failed to parse Qwen JSON: {cleaned[:200]}")

        return {
            "full_attributes": parsed.get("full_attributes", {}),
            "selected_attributes": parsed.get("selected_attributes", {}),
            "flux_prompt": parsed.get("flux_prompt", ""),
            "timing": round(time.time() - t0, 3)
        }

    # ============================================================
    # 2. FLUX IMAGE GENERATION (Accepts BYTES now)
    # ============================================================

    def _flux_generate(self, flux_prompt: str, original_image_bytes: bytes) -> Dict:
        
        # Encode the bytes passed in memory
        orig_b64 = base64.b64encode(original_image_bytes).decode("utf-8")

        payload = {
            "prompt": flux_prompt,
            "num_inference_steps": 10,
            "guidance_scale": 4.0,
            "seed": 42,
            "images_base64": [orig_b64]
        }

        resp = self.session.post(
            self.flux_api_endpoint,
            json=payload,
            timeout=300
        )

        if resp.status_code != 200:
            raise RuntimeError(f"Flux error {resp.status_code}: {resp.text}")

        img = resp.json().get("image") or resp.json().get("output")
        if not img:
            raise RuntimeError("Flux returned no image.")

        return {"image_b64": img}

    # ============================================================
    # 3. ORCHESTRATOR
    # ============================================================

    def process(self, reference_image_bytes: bytes, original_image_bytes: bytes, user_prompt: str) -> Dict:

        print("[1] Calling Qwen-VL-4B...")
        qwen = self._qwen_single_call(reference_image_bytes, user_prompt)
        print("  ✓ Qwen OK")

        print("[2] Calling Flux2...")
        flux = self._flux_generate(qwen["flux_prompt"], original_image_bytes)
        print("  ✓ Flux OK")

        saved_path = self.save_image(flux["image_b64"], prefix="edited")

        return {
            "full_attributes": qwen["full_attributes"],
            "selected_attributes": qwen["selected_attributes"],
            "flux_prompt": qwen["flux_prompt"],
            "edited_image_base64": flux["image_b64"],
            "timing": qwen["timing"],
            "edited_image_path": saved_path
        }


# ============================================================
# RUNNER (Updated for Multipart)
# ============================================================
@router.post("")
async def run_pipeline(
    reference_image: UploadFile = File(...),
    original_image: UploadFile = File(...),
    user_prompt: str = Form(...)
):
    # Read bytes from the uploaded files
    ref_bytes = await reference_image.read()
    orig_bytes = await original_image.read()
    
    # Pass bytes and prompt string to the pipeline
    return ImageEditingPipeline().process(ref_bytes, orig_bytes, user_prompt)


# ============================================================
# CLI MAIN (Adapted to read files into bytes)
# ============================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 4:
        print("Usage: python REPLICATIONpipeline.py <ref.jpg> <ori.jpg> <prompt>")
        sys.exit(1)

    ref_path = sys.argv[1]
    ori_path = sys.argv[2]
    prompt = " ".join(sys.argv[3:])

    # Simulate the endpoint by reading files into bytes here
    try:
        with open(ref_path, "rb") as f:
            ref_bytes = f.read()
        with open(ori_path, "rb") as f:
            ori_bytes = f.read()
            
        result = ImageEditingPipeline().process(ref_bytes, ori_bytes, prompt)
        print(json.dumps(result, indent=2))
        
    except FileNotFoundError as e:
        print(f"Error: {e}")