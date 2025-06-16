"""
File handling utilities.
"""

import os
import json
from typing import Any, Dict, Optional
import logging

logger = logging.getLogger(__name__)


def ensure_directory_exists(directory_path: str) -> bool:
    """
    Ensure that a directory exists, creating it if necessary.
    
    Args:
        directory_path: Path to the directory
        
    Returns:
        True if directory exists or was created successfully
    """
    try:
        if not os.path.exists(directory_path):
            os.makedirs(directory_path)
            logger.info(f"Created directory: {directory_path}")
        return True
    except OSError as e:
        logger.error(f"Failed to create directory {directory_path}: {e}")
        return False


def load_json_file(file_path: str, default: Optional[Any] = None) -> Any:
    """
    Load data from a JSON file.
    
    Args:
        file_path: Path to the JSON file
        default: Default value to return if file doesn't exist or is invalid
        
    Returns:
        Loaded data or default value
    """
    try:
        if not os.path.exists(file_path):
            logger.warning(f"JSON file not found: {file_path}")
            return default
            
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            logger.debug(f"Loaded JSON data from: {file_path}")
            return data
            
    except (json.JSONDecodeError, IOError) as e:
        logger.error(f"Failed to load JSON file {file_path}: {e}")
        return default


def save_json_file(data: Any, file_path: str, indent: int = 2) -> bool:
    """
    Save data to a JSON file.
    
    Args:
        data: Data to save
        file_path: Path to save the file
        indent: JSON indentation level
        
    Returns:
        True if saved successfully
    """
    try:
        # Ensure directory exists
        directory = os.path.dirname(file_path)
        if directory and not ensure_directory_exists(directory):
            return False
            
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
            logger.debug(f"Saved JSON data to: {file_path}")
            return True
            
    except (IOError, TypeError) as e:
        logger.error(f"Failed to save JSON file {file_path}: {e}")
        return False


def get_file_size(file_path: str) -> Optional[int]:
    """
    Get the size of a file in bytes.
    
    Args:
        file_path: Path to the file
        
    Returns:
        File size in bytes, or None if file doesn't exist
    """
    try:
        return os.path.getsize(file_path)
    except OSError:
        return None


def is_file_readable(file_path: str) -> bool:
    """
    Check if a file exists and is readable.
    
    Args:
        file_path: Path to the file
        
    Returns:
        True if file is readable
    """
    return os.path.isfile(file_path) and os.access(file_path, os.R_OK)


def get_file_extension(file_path: str) -> str:
    """
    Get the file extension (without the dot).
    
    Args:
        file_path: Path to the file
        
    Returns:
        File extension in lowercase
    """
    return os.path.splitext(file_path)[1].lower().lstrip('.')


def list_files_with_extension(directory: str, extension: str) -> list[str]:
    """
    List all files in a directory with a specific extension.
    
    Args:
        directory: Directory to search
        extension: File extension (without dot)
        
    Returns:
        List of file paths
    """
    if not os.path.isdir(directory):
        return []
    
    files = []
    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        if os.path.isfile(file_path) and get_file_extension(file_path) == extension.lower():
            files.append(file_path)
    
    return sorted(files)
