from src.agent.tools.prediction.tool import get_prediction
from src.agent.tools.llm_opinion.tool import get_llm_opinion
from src.agent.tools.global_expl.tool import get_global_explanation
from src.agent.tools.local_expl.tool import get_local_explanation
from src.agent.tools.performance.tool import get_model_performance
from src.agent.tools.data_info.tool import get_data_information
from src.agent.tools.model_info.tool import get_model_information
from src.agent.tools.output_info.tool import get_output_information
from src.agent.tools.why_not.tool import explain_why_not
from src.agent.tools.how_to_be.tool import explain_how_to_be_that
from src.agent.tools.how_to_still.tool import explain_how_to_still_be_this
from src.agent.tools.what_if.tool import explain_what_if

__all__ = [
    "get_prediction",
    "get_llm_opinion",
    "get_global_explanation",
    "get_local_explanation",
    "get_model_performance",
    "get_data_information",
    "get_model_information",
    "get_output_information",
    "explain_why_not",
    "explain_how_to_be_that",
    "explain_how_to_still_be_this",
    "explain_what_if",
]
