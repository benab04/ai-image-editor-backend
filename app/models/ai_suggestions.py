"""
AI Suggestions Model
Handles communication with the Modal Qwen-VL-H100 Endpoint and Flux Endpoint.
"""
import base64
import httpx
import json
import traceback
import re
from app.ai_suggestions.prompts import SYSTEM_PROMPT_LUA
from app.ai_suggestions.schemas import AIAnalysisResponse, ProcessResponse

# 🔴 CONFIGURATION
# Qwen-VL Endpoint (Analysis)
MODAL_ENDPOINT = "https://rohan-iiciitkgp--qwen-vl-h100-prod-fastapi-app.modal.run/generate"
# Flux Endpoint (Processing)
FLUX_ENDPOINT = "https://benabijucomposit-create--flux-2-production-fastapi-app.modal.run/generate"

# Safeguard suffix to prevent hallucination during editing
SAFEGUARD_SUFFIX = "Apply only this change. Leave everything else unchanged."

class AISuggestionsModel:
    def __init__(self):
        self.timeout = 120.0  # 2 minutes timeout for large model inference
        
    async def analyze_image(self, image_content: bytes) -> AIAnalysisResponse:
        """
        Send image to Modal endpoint for Qwen-VL analysis to generate suggestions.
        """
        try:
            # 1. Encode Image
            base64_image = base64.b64encode(image_content).decode('utf-8')
            
            # 2. Prepare Payload
            payload = {
                "prompt": SYSTEM_PROMPT_LUA,
                "images": base64_image,
                "max_tokens": 2048,
                "parse_json": True
            }
            
            # 3. Async API Call
            print(f"🚀 [AI Analysis] Sending request to Qwen-VL Endpoint...")
            
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    MODAL_ENDPOINT,
                    json=payload,
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code != 200:
                    raise Exception(f"Provider Error {response.status_code}: {response.text}")
                
                # 4. Parse Response (Robust JSON Extraction)
                raw_response = response.json()
                json_str = ""
                
                # Extract the actual JSON string from various possible wrapper fields
                if isinstance(raw_response, dict) and "content" in raw_response:
                    json_str = raw_response["content"]
                elif isinstance(raw_response, dict) and "generated_text" in raw_response:
                    json_str = raw_response["generated_text"]
                else:
                    print(f"⚠️ Warning: Unknown response format. Keys: {raw_response.keys() if isinstance(raw_response, dict) else 'Not a dict'}")
                    json_str = json.dumps(raw_response)

                # 5. Clean Markdown (Qwen sometimes adds ```json ... ```)
                if isinstance(json_str, str):
                    clean_str = json_str.strip()
                    if clean_str.startswith("```"):
                        clean_str = re.sub(r"^```[a-zA-Z]*\n", "", clean_str)
                        clean_str = re.sub(r"\n```$", "", clean_str)
                    
                    # Parse inner string to dict
                    actual_data = json.loads(clean_str)
                else:
                    actual_data = raw_response

                # 6. Validate with Pydantic
                analysis = AIAnalysisResponse(**actual_data)
                
                print(f"✅ [AI Analysis] Success! Parsed {len(analysis.suggestions)} suggestions.")
                return analysis

        except json.JSONDecodeError as e:
            print(f"❌ JSON Parsing Failed. The model returned invalid JSON text.")
            print(f"Trace: {str(e)}")
            raise ValueError("AI returned invalid JSON format.")
            
        except httpx.ReadTimeout:
            raise TimeoutError("The AI analysis took too long to respond.")
            
        except Exception as e:
            print(f"❌ [AI Analysis] Error: {str(e)}")
            print(traceback.format_exc())
            raise e

    async def process_enhancement(self, image_content: bytes, prompt: str, rank: int) -> ProcessResponse:
        """
        Sends image + prompt to Flux to generate the enhanced version.
        """
        try:
            # 1. Prepare the Prompt with Safeguards
            final_prompt = f"{prompt}{SAFEGUARD_SUFFIX}"
            
            # 2. Encode Image
            base64_image = base64.b64encode(image_content).decode('utf-8')

            # 3. Prepare Payload (Strictly matching Flux API requirements)
            payload = {
                "prompt": final_prompt,
                "num_inference_steps": 10,
                "guidance_scale": 4.5,
                "seed": 42, # Remove this line if you want random results every time
                "images_base64": [base64_image] 
            }

            print(f"🎨 [AI Flux] Processing Rank {rank}: '{final_prompt}'")

            # 4. Call Flux API
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    FLUX_ENDPOINT,
                    json=payload,
                    headers={"Content-Type": "application/json"}
                )

                if response.status_code != 200:
                    raise Exception(f"Flux API Error {response.status_code}: {response.text}")

                # 5. Handle Response
                result = response.json()
                output_b64 = ""
                
                # Handle various return formats
                if isinstance(result, str):
                    output_b64 = result
                elif isinstance(result, dict) and "image" in result:
                    output_b64 = result["image"]
                elif isinstance(result, list) and len(result) > 0:
                    output_b64 = result[0]
                else:
                    # Fallback attempt
                    output_b64 = str(result)

                return ProcessResponse(
                    success=True,
                    rank_processed=rank,
                    processed_image_base64=output_b64,
                    final_prompt_used=final_prompt,
                    message="Enhancement applied successfully"
                )

        except Exception as e:
            print(f"❌ [AI Flux] Failed: {str(e)}")
            print(traceback.format_exc())
            raise e