"""
Utility functions for file operations
"""
import os
from datetime import datetime


def create_timestamped_folder(base_folder: str) -> tuple[str, str]:
    """
    Create a folder with a timestamp
    
    Args:
        base_folder: Base folder path
        
    Returns:
        Tuple of (folder_path, timestamp)
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder_path = os.path.join(base_folder, timestamp)
    os.makedirs(folder_path, exist_ok=True)
    return folder_path, timestamp


def ensure_folder_exists(folder_path: str) -> None:
    """
    Ensure a folder exists, create if it doesn't
    
    Args:
        folder_path: Path to the folder
    """
    os.makedirs(folder_path, exist_ok=True)
