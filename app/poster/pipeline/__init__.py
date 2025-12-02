"""
Image generation pipeline package.
"""

# Lazy imports to avoid circular dependencies
# Import functions directly from pipeline.pipeline when needed

__all__ = ['run_pipeline', 'run_pipeline_from_base64']

def __getattr__(name):
    """Lazy import to avoid circular dependencies."""
    if name in ('run_pipeline', 'run_pipeline_from_base64'):
        from .pipeline import run_pipeline, run_pipeline_from_base64
        return run_pipeline if name == 'run_pipeline' else run_pipeline_from_base64
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
