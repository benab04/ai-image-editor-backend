import logging
from typing import Dict, Any
from langgraph.graph import StateGraph, END

from app.poster.pipeline.state import PipelineState
# CHANGED: Import the async version of planner
from app.poster.modules.planner import planner_node_async
from app.poster.modules.prompt_generation import generate_step1_prompt_node
from app.poster.modules.gemini_nodes import gemini_node
# Note: Ensure this matches your file name (flux_generator vs flux_generation)
# Based on previous context, it seemed to be flux_generator.py, but your import says flux_generation.
# I will keep your import name to avoid breaking file paths.
from app.poster.modules.flux_generation import flux_node 

logger = logging.getLogger(__name__)

_compiled_graph = None


def route_after_planner(state: PipelineState) -> str:
    """Route after planner: pause for MCQs or continue to prompt generation."""
    awaiting_style_answers = state.get("awaiting_style_answers", False)
    
    if awaiting_style_answers:
        logger.info("Workflow paused - awaiting user preference answers")
        return "end"
    else:
        return "generate_prompt"


def build_graph() -> StateGraph:
    logger.info("Building LangGraph workflow (Tier-based)...")
    
    workflow = StateGraph(PipelineState)
    
    # Nodes
    # CHANGED: Use planner_node_async directly. 
    # Since we are running the graph via ainvoke, async nodes are natively supported.
    workflow.add_node("planner", planner_node_async)
    
    # These functions were converted to 'async def' in previous steps, 
    # so they are automatically compatible with ainvoke.
    workflow.add_node("generate_prompt", generate_step1_prompt_node)
    workflow.add_node("gemini_json", gemini_node("step1"))
    workflow.add_node("flux_generation", flux_node("step1", "image_base64_input"))
    
    # Entry point
    workflow.set_entry_point("planner")
    
    # Routing after planner
    workflow.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "generate_prompt": "generate_prompt",
            "end": END
        }
    )
    
    # Main flow
    workflow.add_edge("generate_prompt", "gemini_json")
    workflow.add_edge("gemini_json", "flux_generation")
    workflow.add_edge("flux_generation", END)
    
    return workflow.compile()


def get_graph():
    """Get or build the compiled graph."""
    global _compiled_graph
    if _compiled_graph is None:
        logger.info("Building LangGraph workflow...")
        _compiled_graph = build_graph()
        logger.info("Graph built and cached")
    return _compiled_graph