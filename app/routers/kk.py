import os
import traceback
import json
import httpx
import asyncio
from dotenv import load_dotenv
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse
from typing import List

load_dotenv()

router = APIRouter(
    prefix="",
    tags=["KOntinuous Kontext"],
    responses={404: {"description": "Not found"}},
)

KK_URL = os.getenv("KK_URL")

@router.post("/api/v1/kk/add")
async def kk_add(
    session_id: str = Form(...),
    new_prompt: str = Form(...),
    prev_slider: str = Form("[]"),
    prev_prompts: str = Form("[]"),
    image: UploadFile = File(...),
):
    api_url = f"{KK_URL}/decompose_and_generate"
    print(f"Forwarding request to: {api_url}")
    try:
        # 2. Read the file content to forward it
        file_content = await image.read()
        print(prev_slider)
        print(prev_prompts)
        # Parse JSON strings
        try:
            prev_slider_list = json.loads(prev_slider)
            prev_prompts_list = json.loads(prev_prompts)

            print(prev_slider_list)
            print(prev_prompts_list)
        except json.JSONDecodeError:
            prev_slider_list = []
            prev_prompts_list = []
            
        # Ensure prev_slider_list contains floats
        prev_slider_list = [float(x) for x in prev_slider_list]

        # 3. Reconstruct the payload for the upstream request
        files_payload = {"image": (image.filename, file_content, image.content_type)}
        data_payload = {
            "prompt": new_prompt,
            "session_id": session_id,
            "prev_prompts": prev_prompts_list,   
            "prev_sliders": prev_slider_list,
            "gen_seed": 64
        }

        # print(data_payload)
        
        timeout_config = httpx.Timeout(4200.0, connect=60.0)

        async with httpx.AsyncClient(timeout=timeout_config) as client:
            upstream_response = None
            for attempt in range(3):
                try:
                    upstream_response = await client.post(
                        api_url, data=data_payload, files=files_payload
                    )
                    if upstream_response.status_code == 200:
                        break
                    # If not 200, we might want to retry or just return the error.
                    # For now, let's assume 5xx from upstream might be worth retrying, 
                    # but usually we only retry connection errors. 
                    # If we got a response, we break.
                    break 
                except httpx.RequestError as e:
                    print(f"Attempt {attempt+1} failed: {e}")
                    if attempt == 2:
                        raise HTTPException(status_code=502, detail=f"Upstream service unavailable: {str(e)}")
                    await asyncio.sleep(1)

            if upstream_response is None:
                 raise HTTPException(status_code=502, detail="Upstream service unavailable")

            if upstream_response.status_code != 200:
                print(f"Upstream Error: {upstream_response.text}")
                return JSONResponse(
                    status_code=upstream_response.status_code,
                    content={
                        "detail": "Error from AI Service",
                        "upstream_error": upstream_response.text,
                    },
                )

            response = upstream_response.json()
            # Extract the last slider value if available, else 1.0
            new_slider_val = response.get('strengths', [1.0])[-1] if response.get('strengths') else 1.0
            print(new_slider_val,"-->this is new slider value")
            final_response = {
                "image_base64": response.get('image_base64'),
                "new_slider": new_slider_val
            }
            return final_response
            
    except httpx.ReadTimeout:
        print("Error: Upstream service timed out.")
        raise HTTPException(
            status_code=504, detail="AI Service timed out processing the image."
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/v1/kk/process")
async def kk_process(
    session_id: str = Form(...),
    prev_slider: str = Form("[]"),
    prev_prompts: str = Form("[]"),
    image: UploadFile = File(...)
):
    api_url = f"{KK_URL}/generate_with_strengths"
    print(f"Forwarding request to: {api_url}")
    try:
        file_content = await image.read()
        # Parse JSON strings
        try:
            prev_slider_list = json.loads(prev_slider)
            prev_prompts_list = json.loads(prev_prompts)
        except json.JSONDecodeError:
            prev_slider_list = []
            prev_prompts_list = []

        print(prev_slider_list,"prev_slider_list")
        print(prev_prompts_list,"prev_prompts_list")    
        # Ensure prev_slider_list contains floats
        # prev_slider_list = [float(x) for x in prev_slider_list]
        print(prev_slider_list,"prev_slider_list after conversion")
        files_payload = {"image": (image.filename, file_content, image.content_type)}
        data_payload = {
            "session_id": session_id,
            "prompts": json.dumps(prev_prompts_list),
            "strengths": json.dumps(prev_slider_list),
            "gen_seed": 64
        }

        print(data_payload,"data_payload")

        timeout_config = httpx.Timeout(4200.0, connect=60.0)

        async with httpx.AsyncClient(timeout=timeout_config) as client:
            upstream_response = None
            for attempt in range(3):
                try:
                    upstream_response = await client.post(
                        api_url, data=data_payload, files=files_payload
                    )
                    if upstream_response.status_code == 200:
                        break
                    break
                except httpx.RequestError as e:
                    print(f"Attempt {attempt+1} failed: {e}")
                    if attempt == 2:
                        raise HTTPException(status_code=502, detail=f"Upstream service unavailable: {str(e)}")
                    await asyncio.sleep(1)

            if upstream_response is None:
                 raise HTTPException(status_code=502, detail="Upstream service unavailable")

            if upstream_response.status_code != 200:
                print(f"Upstream Error: {upstream_response.text}")
                return JSONResponse(
                    status_code=upstream_response.status_code,
                    content={
                        "detail": "Error from AI Service",
                        "upstream_error": upstream_response.text,
                    },
                )

            response = upstream_response.json()
            final_response = {
                "image_base64": response.get('image_base64') or response.get('image_base64')
            }
            return final_response
            
    except httpx.ReadTimeout:
        print("Error: Upstream service timed out.")
        raise HTTPException(
            status_code=504, detail="AI Service timed out processing the image."
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/generate")
async def generate(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    slider_value: str = Form(...),
    num_inference_steps: int = Form(10),
    seed: int = Form(10),
):
    api_url = f"{KK_URL}/generate"
    print(f"Forwarding request to: {api_url}")
    try:
        file_content = await file.read()
        files_payload = {"file": (file.filename, file_content, file.content_type)}
        data_payload = {
            "prompt": prompt,
            "slider_value": slider_value,
            "num_inference_steps": num_inference_steps,
            "seed": seed,
        }
        timeout_config = httpx.Timeout(420.0, connect=60.0)
        async with httpx.AsyncClient(timeout=timeout_config) as client:
            upstream_response = await client.post(
                api_url, data=data_payload, files=files_payload
            )
            if upstream_response.status_code != 200:
                return JSONResponse(
                    status_code=upstream_response.status_code,
                    content={"detail": "Error from AI Service", "upstream_error": upstream_response.text},
                )
            return upstream_response.json()
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/decompose_and_generate")
async def decompose_and_generate(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    session_id: str = Form("1234567890"),
    seed: int = Form(64),
):
    api_url = f"{KK_URL}/decompose_and_generate"
    print(f"Forwarding request to: {api_url}")
    try:
        file_content = await file.read()
        files_payload = {"image": (file.filename, file_content, file.content_type)}
        data_payload = {
            "prompt": prompt,
            "gen_seed": seed,
            "session_id": session_id,
        }
        timeout_config = httpx.Timeout(420.0, connect=60.0)
        async with httpx.AsyncClient(timeout=timeout_config) as client:
            upstream_response = await client.post(
                api_url, data=data_payload, files=files_payload
            )
            if upstream_response.status_code != 200:
                return JSONResponse(
                    status_code=upstream_response.status_code,
                    content={"detail": "Error from AI Service", "upstream_error": upstream_response.text},
                )
            return upstream_response.json()
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/generate_with_strengths")
async def generate_with_strengths(
    file: UploadFile = File(...),
    prompts: List[str] = Form(...),
    session_id: str = Form("1234567890"),
    strengths: List[str] = Form(...),
    seed: int = Form(64),
):
    api_url = f"{KK_URL}/generate_with_strengths"
    print(f"Forwarding request to: {api_url}")
    try:
        parsed_strengths = []
        for s in strengths:
            parts = s.split(',')
            for p in parts:
                try:
                    parsed_strengths.append(float(p.strip()))
                except ValueError:
                    raise HTTPException(status_code=400, detail=f"Invalid strength value: {p}")

        parsed_prompts = []
        for p in prompts:
            if len(prompts) == 1 and "," in p and len(parsed_strengths) > 1:
                 parsed_prompts.extend([x.strip() for x in p.split(',')])
            else:
                 parsed_prompts.append(p)

        file_content = await file.read()
        files_payload = {"image": (file.filename, file_content, file.content_type)}
        data_payload = {
            "prompts": parsed_prompts,
            "strengths": parsed_strengths,
            "gen_seed": seed,
            "session_id": session_id,
        }
        timeout_config = httpx.Timeout(420.0, connect=60.0)
        async with httpx.AsyncClient(timeout=timeout_config) as client:
            upstream_response = await client.post(
                api_url, data=data_payload, files=files_payload
            )
            if upstream_response.status_code != 200:
                return JSONResponse(
                    status_code=upstream_response.status_code,
                    content={"detail": "Error from AI Service", "upstream_error": upstream_response.text},
                )
            return upstream_response.json()
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))