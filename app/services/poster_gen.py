
"""
Interactive Poster Generation Script
Uses Flux.2 and Qwen3-VL for professional poster generation.
"""
import json
import requests
from typing import Dict, Optional, Any
import os
import base64
import re
from datetime import datetime
import random


class PosterGenerationPipeline:
    def __init__(self, qwen_simple_url: str, flux_url: str, vlm_url: Optional[str] = None):
        self.qwen_simple_url = qwen_simple_url.rstrip('/')
        self.flux_url = flux_url.rstrip('/')
        self.vlm_url = vlm_url.rstrip('/') if vlm_url else None

        # Flux.2 Parameter Defaults
        self.defaults = {
            "width": 1024,
            "height": 1536,
            "txt2img_steps": 40,
            "txt2img_guidance": 4.5,  # Good balance for prompt adherence
            "img2img_steps": 15,
            "img2img_guidance": 1.5,  # Lower guidance helps blending with reference
            "img2img_strength": 0.75  # 0.75 = Stick to reference structure but allow changes
        }

        print(f"✓ Pipeline initialized using Flux.2 API: {self.flux_url}")
        if self.vlm_url:
            print(f"✓ VLM configured: {self.vlm_url}")
        else:
            print("⚠️ VLM not configured - relying on text-only LLM")

    def _encode_image_to_base64(self, image_path: str) -> Optional[str]:
        """Helper to reliably encode images for API calls."""
        try:
            if not os.path.exists(image_path):
                print(f"❌ Image not found: {image_path}")
                return None
            with open(image_path, 'rb') as img_file:
                return base64.b64encode(img_file.read()).decode('utf-8')
        except Exception as e:
            print(f"❌ Error encoding image: {e}")
            return None

    def _call_llm(self, prompt: str, system_prompt: str = None, max_tokens: int = 1024) -> Optional[str]:
        """Generic wrapper for Qwen/LLM calls."""
        try:
            full_prompt = f"{system_prompt}\n\nUser: {prompt}\n\nAssistant:" if system_prompt else prompt
            payload = {"prompt": full_prompt, "max_tokens": max_tokens}

            response = requests.post(
                f"{self.qwen_simple_url}/generate",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=60
            )
            response.raise_for_status()
            result = response.json()

            # Robust response extraction
            if isinstance(result, dict):
                return result.get('response', result.get('text', result.get('output', str(result)))).strip()
            return str(result).strip()
        except Exception as e:
            print(f"❌ LLM Call Failed: {e}")
            return None

    def collect_user_requirements(self, initial_idea: str, preset_answers: Optional[str] = None) -> Dict[str, str]:
        """
        Interactive phase: Ask dynamic questions to clarify the user's intent.
        If preset_answers is provided, skip the interactive part.
        """
        print("\n" + "=" * 60)
        print("💬 CLARIFYING YOUR VISION")
        print("=" * 60 + "\n")

        # If preset answers are provided, use them directly
        if preset_answers:
            print("📋 Using preset answers:")
            print("-" * 60)
            print(preset_answers)
            print("-" * 60 + "\n")
            return {
                "initial_idea": initial_idea,
                "clarifications": preset_answers,
                "combined_context": f"Idea: {initial_idea}\nDetails: {preset_answers}"
            }

        # System prompt for Qwen to generate questions
        question_generation_prompt = f"""You are helping a user create a poster. Based on their initial idea, generate a comprehensive list of natural language questions to understand their requirements. 
        Dont ask questions regarding things that the user has already answered in the initial idea.

User's initial idea: {initial_idea}

Generate 5-8 natural language questions that cover:
1. Main purpose/type of poster
2. Target audience
3. Main message/content
4. Artistic style preference
5. Color palette preference
6. Visual elements needed
7. Mood/atmosphere (optional)
8. Any specific details (dates, locations, text, etc.)

Format your response as a numbered list of questions. Be conversational and friendly. Ask all questions at once."""

        questions_text = self._call_llm(
            prompt=f"User Idea: {initial_idea}\nGenerate questions:",
            system_prompt=question_generation_prompt
        )

        if not questions_text:
            questions_text = "1. What is the specific mood? (e.g. dark, corporate)\n2. Are there any specific colors?\n3. Any text that must appear?"

        print("Please answer the following to help us refine the design:\n")
        print(questions_text)
        print("\n" + "-" * 60)

        user_answers = input("Your Answers (free text): ").strip()

        return {
            "initial_idea": initial_idea,
            "clarifications": user_answers,
            "combined_context": f"Idea: {initial_idea}\nDetails: {user_answers}"
        }

    def _call_vlm(self, prompt: str, image_path: str) -> Optional[str]:
        """
        Call Qwen3-VL API with image and prompt.
        
        API: POST /generate (multipart/form-data)
        - prompt: string (required)
        - images: file[] (required)
        
        Response: {"answer": "...", "request_id": "...", "processing_time": 1.23, "num_images": 1}
        """
        if not self.vlm_url:
            return None
            
        try:
            # Prepare multipart form data
            files = [
                ('images', (os.path.basename(image_path), open(image_path, 'rb'), 'image/jpeg'))
            ]
            
            data = {
                "prompt": prompt
            }
            
            print(f"📤 Sending request to Qwen3-VL...")
            response = requests.post(
                f"{self.vlm_url}/generate",
                data=data,
                files=files,
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            
            # Extract 'answer' field from response
            if isinstance(result, dict):
                answer = result.get('answer')
                if answer:
                    print(f"✅ VLM response received (processing time: {result.get('processing_time', 'N/A')}s)")
                    return answer
                else:
                    print(f"⚠️ No 'answer' field in response. Keys: {list(result.keys())}")
                    return str(result)
            return str(result)
            
        except Exception as e:
            print(f"❌ VLM API call failed: {e}")
            return None

    def generate_flux_prompt(self, context: Dict[str, str], reference_image_path: Optional[str] = None) -> Optional[str]:
        """
        Uses VLM (if image exists) or LLM to generate a natural language Flux prompt.
        Returns text string to be sent directly to Flux API.
        """
        print("\n" + "=" * 60)
        print("🧠 DESIGNING PROMPT")
        print("=" * 60 + "\n")

        # System prompt for generating natural language prompt
        system_prompt = """You are an expert poster designer. Your task is to analyze user requirements and optionally a reference image, then generate a clear, concise text prompt for an image generation model (Flux).

CRITICAL PRIORITY RULES (follow in this order):
1. USER TEXT REQUIREMENTS ARE ABSOLUTE PRIORITY - Use everything the user specified in their text exactly as stated
2. Reference image styling is SECONDARY - Only extract and use style elements from the reference image that complement and don't contradict user requirements

INSTRUCTIONS:
- Analyze the user's initial idea and their detailed answers
- If a reference image is provided, examine its style, composition, colors, lighting, and mood
- Reason about what subject, background, text elements, and style to use
- Generate a natural, flowing text prompt (NOT JSON, NOT structured format) that describes the poster
- Keep it simple and clear - no hardcoded labels, no overspecification
- Only include details you can reasonably determine from the inputs
- If user hasn't specified something and reference image doesn't provide it clearly, don't force details

WHAT TO INCLUDE:
- Main subject/visual elements (what the poster shows)
- Background description
- Any text elements mentioned by user in quotations (titles, dates, call-to-action)
- Color palette (only if specified by user or clearly visible in reference)
- Artistic style (only if specified by user or clearly visible in reference)
- Mood/atmosphere (only if specified by user or clearly visible in reference)
- Lighting (if relevant and can be determined)

OUTPUT FORMAT:
Return ONLY the text prompt itself, nothing else. No explanations, no markdown, no code blocks. Just a natural language description of the poster ready to be used by Flux image generation."""

        user_prompt = f"User Context:\n{context['combined_context']}"
        
        generated_prompt = None

        # If we have a VLM and a reference image, use them to extract style
        if self.vlm_url and reference_image_path and os.path.exists(reference_image_path):
            print(f"👁️  Analyzing reference image: {reference_image_path}")
            
            # Full prompt for VLM
            full_prompt = f"{system_prompt}\n\nAnalyze the image and the user context below. Keep the image's composition structure but apply the user's subject/colors.\n\n{user_prompt}"
            
            # Use the new Qwen3-VL API
            generated_prompt = self._call_vlm(full_prompt, reference_image_path)
            
            if not generated_prompt:
                print("⚠️ VLM extraction failed, falling back to text-only LLM.")
                generated_prompt = self._call_llm(user_prompt, system_prompt, max_tokens=512)
        else:
            print("🤖 Using Text-Only analysis")
            generated_prompt = self._call_llm(user_prompt, system_prompt, max_tokens=512)

        if not generated_prompt:
            print("❌ No response from model")
            return None

        # Clean up the response
        # Remove any markdown code blocks if present
        clean_prompt = generated_prompt
        if "```" in clean_prompt:
            clean_prompt = clean_prompt.replace("```", "").strip()
        
        clean_prompt = clean_prompt.strip()

        print("✅ Prompt generated")
        print("-" * 60)
        print(clean_prompt)
        print("-" * 60)

        return clean_prompt

    def _create_fallback_prompt(self, context: Dict[str, str]) -> str:
        """Create a fallback text prompt when model fails."""
        idea = context.get('initial_idea', 'Movie poster')
        details = context.get('clarifications', '')
        
        return f"A movie poster for '{idea}'. {details}. Cinematic style, professional lighting, high resolution."

    def generate_poster(self, prompt_str: str, reference_image_path: Optional[str] = None) -> Optional[Dict]:
        """
        Calls Flux.2 API.
        - If reference_image is provided, uses Img2Img.
        - Sends the text string as the prompt.
        """
        print("\n" + "=" * 60)
        print("🎨 GENERATING IMAGE (Flux.2)")
        print("=" * 60 + "\n")

        print(f"📝 Prompt: {prompt_str[:100]}...")

        # Base Payload - Send prompt string directly to Flux.2
        payload = {
            "prompt": prompt_str,
            "output_format": "png",
            "width": self.defaults["width"],
            "height": self.defaults["height"]
        }

        # Logic for Image-to-Image (Reference Mode)
        if reference_image_path:
            print(f"\n📎 Mode: Image-to-Image (Using reference structure)")
            img_b64 = self._encode_image_to_base64(reference_image_path)

            if img_b64:
                # Flux API accepts reference image for img2img
                payload["image"] = img_b64  # Primary reference
                payload["images_base64"] = [img_b64]  # Alternative format some APIs use
                payload["strength"] = self.defaults["img2img_strength"]
                payload["num_inference_steps"] = self.defaults["img2img_steps"]
                payload["guidance_scale"] = self.defaults["img2img_guidance"]
                print(f"   Strength: {self.defaults['img2img_strength']}")
                print(f"   Steps: {self.defaults['img2img_steps']}")
                print(f"   Guidance: {self.defaults['img2img_guidance']}")
            else:
                print("⚠️ Failed to load reference image. Reverting to Txt2Img.")
                payload["num_inference_steps"] = self.defaults["txt2img_steps"]
                payload["guidance_scale"] = self.defaults["txt2img_guidance"]
        else:
            print(f"\n✨ Mode: Text-to-Image (Creation from scratch)")
            payload["num_inference_steps"] = self.defaults["txt2img_steps"]
            payload["guidance_scale"] = self.defaults["txt2img_guidance"]
            print(f"   Steps: {self.defaults['txt2img_steps']}")
            print(f"   Guidance: {self.defaults['txt2img_guidance']}")

        # Send Request
        try:
            print(f"\n⏳ Requesting generation ({payload['width']}x{payload['height']})... (30-60s)")
            response = requests.post(
                f"{self.flux_url}/generate",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=180
            )
            response.raise_for_status()
            print("✅ Generation successful!")
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"❌ Flux API Error: {e}")
            if hasattr(e, 'response') and e.response:
                print(f"Server said: {e.response.text[:500]}")
            return None

    def save_image(self, result: Dict, prompt_str: str) -> Optional[str]:
        """Saves result to disk."""
        output_dir = "./posters"
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"poster_{timestamp}.png"
        path = os.path.join(output_dir, filename)

        # Handle URL vs Base64 response
        try:
            image_data = None
            if result.get('image_url') or result.get('url'):
                url = result.get('image_url') or result.get('url')
                print(f"📥 Downloading result from URL...")
                image_data = requests.get(url, timeout=60).content
            elif result.get('image') or result.get('image_base64'):
                b64 = result.get('image') or result.get('image_base64')
                if "," in b64:
                    b64 = b64.split(",")[1]
                image_data = base64.b64decode(b64)

            if image_data:
                with open(path, 'wb') as f:
                    f.write(image_data)
                print(f"\n✅ SAVED: {path}")
                return path
            else:
                print("⚠️ No image data found in response.")
                print(f"Response keys: {list(result.keys())}")
                return None
        except Exception as e:
            print(f"❌ Save failed: {e}")
            return None

    def run(self, preset_idea: Optional[str] = None, preset_ref_image: Optional[str] = None, preset_answers: Optional[str] = None):
        """
        Main execution flow.
        Can run interactively or with preset values for automated testing.
        """
        print("=" * 60)
        print("🚀 FLUX.2 POSTER STUDIO")
        print("=" * 60)

        # 1. Get Idea
        if preset_idea:
            idea = preset_idea
            print(f"\n📌 Poster Idea: {idea}")
        else:
            try:
                idea = input("\nEnter your poster idea: ").strip()
            except EOFError:
                print("No input detected. Exiting.")
                return None
            
            if not idea:
                print("No idea provided. Exiting.")
                return None

        # 2. Get Reference (Optional)
        if preset_ref_image:
            ref_path = preset_ref_image
            if os.path.exists(ref_path):
                print(f"📎 Reference Image: {ref_path}")
            else:
                print(f"⚠️ Reference image not found: {ref_path}")
                ref_path = None
        else:
            try:
                ref_path = input("(Optional) Reference image path: ").strip()
            except EOFError:
                ref_path = None
                
            if ref_path and not os.path.exists(ref_path):
                print("⚠️ Image not found, ignoring.")
                ref_path = None

        # 3. Collect Requirements
        context = self.collect_user_requirements(idea, preset_answers)

        # 4. Generate Prompt (JSON)
        prompt_json = self.generate_flux_prompt(context, ref_path)
        if not prompt_json:
            print("❌ Failed to generate prompt.")
            return None

        # 5. Generate Image
        result = self.generate_poster(prompt_json, ref_path)

        # 6. Save
        if result:
            saved_path = self.save_image(result, idea)
            if saved_path:
                print("\n" + "=" * 60)
                print("🎉 POSTER GENERATION COMPLETE!")
                print("=" * 60)
                return {"status": "success", "path": saved_path, "result": result}
        
        print("❌ Generation failed.")
        return None


def load_modal_urls() -> Dict[str, str]:
    """Legacy loader for modal_url file compatibility."""
    urls = {}
    try:
        if os.path.exists('modal_url'):
            with open('modal_url', 'r') as f:
                for line in f:
                    if '=' in line and not line.startswith('#'):
                        k, v = line.strip().split('=', 1)
                        urls[k.strip()] = v.strip().strip('"\'')
    except Exception:
        pass
    return urls


def main():
    """Main execution function - Interactive mode."""
    # Load Configuration
    urls = load_modal_urls()

    qwen_url = urls.get('QWEN_SIMPLE_API_URL') or os.getenv('QWEN_SIMPLE_API_URL') or "https://sakshamkumar1415--qwen-simple-api-fastapi-app.modal.run"
    flux_url = urls.get('FLUX_URL') or os.getenv('FLUX_URL') or "https://rohankumarpandey234--flux-2-production-fastapi-app.modal.run"
    # New Qwen3-VL API endpoint
    vlm_url = urls.get('QWEN_VL_API_URL') or os.getenv('QWEN_VL_API_URL') or "https://rohankumarpandey234--qwen3-vl-4b-service-test-qwenvlmode-015600.modal.run"

    pipeline = PosterGenerationPipeline(qwen_url, flux_url, vlm_url)
    pipeline.run()


if __name__ == "__main__":
    main()
