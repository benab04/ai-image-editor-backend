"""
Utility functions for image processing
"""
import base64
import io
from PIL import Image
from typing import Union


def decode_base64_image(base64_string: str) -> Image.Image:
    """
    Decode base64 string to PIL Image
    
    Args:
        base64_string: Base64 encoded image string
        
    Returns:
        PIL Image object
        
    Raises:
        ValueError: If the base64 string is invalid
    """
    try:
        # Remove data URL prefix if present
        if "," in base64_string:
            base64_string = base64_string.split(",")[1]
        
        image_data = base64.b64decode(base64_string)
        image = Image.open(io.BytesIO(image_data))
        return image.convert('RGB')
    except Exception as e:
        raise ValueError(f"Invalid base64 image data: {str(e)}")


def encode_image_to_base64(image_path: str) -> str:
    """
    Encode image file to base64 string
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Base64 encoded image string with data URL prefix
        
    Raises:
        ValueError: If the image cannot be encoded
    """
    try:
        with open(image_path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode('utf-8')
            return f"data:image/png;base64,{encoded}"
    except Exception as e:
        raise ValueError(f"Error encoding image: {str(e)}")


def save_image(image: Image.Image, path: str) -> None:
    """
    Save PIL Image to file
    
    Args:
        image: PIL Image object
        path: Destination file path
    """
    image.save(path)
