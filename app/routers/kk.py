import os
import traceback

import httpx
from dotenv import load_dotenv
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse
from typing import  List


load_dotenv()

router = APIRouter(
    prefix="",
    tags=["KOntinuous Kontext"],
    responses={404: {"description": "Not found"}},
)

KK_URL = os.getenv("KK_URL")


@router.post("/generate")
async def kk_process(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    slider_value: str = Form(
        ...
    ),  # Using str is safer for mixed types, cast later if needed
    num_inference_steps: int = Form(10),
    seed: int = Form(10),
):
    api_url = f"{KK_URL}/generate"
    print(f"Forwarding request to: {api_url}")
    print(f"Params: Prompt={prompt}, Slider={slider_value}")
    try:
        # 2. Read the file content to forward it
        file_content = await file.read()

        # 3. Reconstruct the payload for the upstream request
        # 'files' tuple format: (filename, file_bytes, content_type)
        files_payload = {"file": (file.filename, file_content, file.content_type)}

        data_payload = {
            "prompt": prompt,
            "slider_value": slider_value,
            "num_inference_steps": num_inference_steps,
            "seed": seed,
        }

        # 4. Set timeout to match your Frontend (420s / 7 mins)
        # If frontend waits 7 mins, backend must wait at least that long.
        timeout_config = httpx.Timeout(420.0, connect=60.0)

        async with httpx.AsyncClient(timeout=timeout_config) as client:
            upstream_response = await client.post(
                api_url, data=data_payload, files=files_payload
            )

            # 5. Handle Upstream Errors
            if upstream_response.status_code != 200:
                print(f"Upstream Error: {upstream_response.text}")
                return JSONResponse(
                    status_code=upstream_response.status_code,
                    content={
                        "detail": "Error from AI Service",
                        "upstream_error": upstream_response.text,
                    },
                )

            # 6. Return the success response (JSON)
            return upstream_response.json()

    except httpx.ReadTimeout:
        # Handle the specific case where the AI service takes too long
        print("Error: Upstream service timed out.")
        raise HTTPException(
            status_code=504, detail="AI Service timed out processing the image."
        )

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/decompose_and_generate")
async def kk_decompose_and_generate(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    # slider_value: float = Form(1),
    session_id: str = Form("1234567890", description="Session id of the user"),
    # num_inference_steps: int = Form(10),
    seed: int = Form(64),
):
    api_url = f"{KK_URL}/decompose_and_generate"
    print(f"Forwarding request to: {api_url}")
    # print(f"Params: Prompt={prompt}, Slider={slider_value}")
    try:
        # 2. Read the file content to forward it
        file_content = await file.read()

        # 3. Reconstruct the payload for the upstream request
        # 'files' tuple format: (filename, file_bytes, content_type)
        files_payload = {"image": (file.filename, file_content, file.content_type)}

        data_payload = {
            "prompt": prompt,
            # "slider_value": slider_value,
            # "num_inference_steps": num_inference_steps,
            "gen_seed": seed,
            # "session_id": session_id,
            "session_id": "1234567890",
        }

        # 4. Set timeout to match your Frontend (420s / 7 mins)
        # If frontend waits 7 mins, backend must wait at least that long.
        timeout_config = httpx.Timeout(420.0, connect=60.0)

        async with httpx.AsyncClient(timeout=timeout_config) as client:
            upstream_response = await client.post(
                api_url, data=data_payload, files=files_payload
            )

            # 5. Handle Upstream Errors
            if upstream_response.status_code != 200:
                print(f"Upstream Error: {upstream_response.text}")
                return JSONResponse(
                    status_code=upstream_response.status_code,
                    content={
                        "detail": "Error from AI Service",
                        "upstream_error": upstream_response.text,
                    },
                )

            # 6. Return the success response (JSON)
            return upstream_response.json()

    except httpx.ReadTimeout:
        # Handle the specific case where the AI service takes too long
        print("Error: Upstream service timed out.")
        raise HTTPException(
            status_code=504, detail="AI Service timed out processing the image."
        )

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from typing import List
import httpx
import traceback

@router.post("/generate_with_strengths")
async def kk_generate_with_strengths(
    file: UploadFile = File(...),
    prompts: List[str] = Form(...),
    session_id: str = Form("1234567890", description="Session id of the user"),
    # CHANGE 1: Accept List[str] to avoid validation error on "0.5,0.5"
    strengths: List[str] = Form(...), 
    seed: int = Form(64),
):
    api_url = f"{KK_URL}/generate_with_strengths"
    print(f"Forwarding request to: {api_url}")
    
    try:
        # CHANGE 2: Manually parse the strengths to handle Swagger's format
        # This converts ["0.5,0.5"] -> [0.5, 0.5]
        parsed_strengths = []
        for s in strengths:
            # Split by comma in case it's a combined string
            parts = s.split(',')
            for p in parts:
                try:
                    parsed_strengths.append(float(p.strip()))
                except ValueError:
                    raise HTTPException(status_code=400, detail=f"Invalid strength value: {p}")

        # CHANGE 3: Handle prompts similarly if Swagger sends them as one string (Optional but safer)
        parsed_prompts = []
        for p in prompts:
            # Be careful splitting prompts by comma if your text contains commas!
            # Usually for Swagger testing simple prompts, this is fine:
            if len(prompts) == 1 and "," in p and len(parsed_strengths) > 1:
                 # heuristic: if we have 1 prompt string but multiple strengths, 
                 # the user likely sent a comma-separated prompt list.
                 parsed_prompts.extend([x.strip() for x in p.split(',')])
            else:
                 parsed_prompts.append(p)

        file_content = await file.read()
        files_payload = {"image": (file.filename, file_content, file.content_type)}

        data_payload = {
            "prompts": parsed_prompts,     # Send clean list
            "strengths": parsed_strengths, # Send clean list of floats
            "gen_seed": seed,
            "session_id": session_id,
        }

        timeout_config = httpx.Timeout(420.0, connect=60.0)

        async with httpx.AsyncClient(timeout=timeout_config) as client:
            # httpx will correctly serialise the lists into repeated form fields
            # e.g. strengths=0.5&strengths=0.5
            upstream_response = await client.post(
                api_url, data=data_payload, files=files_payload
            )

            if upstream_response.status_code != 200:
                print(f"Upstream Error: {upstream_response.text}")
                return JSONResponse(
                    status_code=upstream_response.status_code,
                    content={
                        "detail": "Error from AI Service",
                        "upstream_error": upstream_response.text,
                    },
                )

            return upstream_response.json()

    except httpx.ReadTimeout:
        print("Error: Upstream service timed out.")
        raise HTTPException(
            status_code=504, detail="AI Service timed out processing the image."
        )

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))