import logging

from base_agent import BaseAgent

logger = logging.getLogger(__name__)


class QAAgent(BaseAgent):
    """
    A Question-Answering Agent that processes documents and provides context-aware answers.
    """

    def get_response(self, query: str, session_id: str) -> str:
        """
        Generate an answer to the query based on the document content and conversation history.

        Args:
            query: User's question about the document
            session_id: Unique identifier for the conversation session
        Returns:
            Tuple of (answer, relevant_section)

        """
        logger.info(
            f"QAAgent generating response for session {session_id}, query='{query}'"
        )
        system_prompt = f"""You are a helpful assistant.
Your task is to answer user questions about the piece of text provided below.

DOCUMENT:
\"\"\" 
{self.document_parser.document_text} 
\"\"\"

INSTRUCTIONS:
- You must ONLY use the text inside the DOCUMENT above to answer. 
- If the answer is found in the DOCUMENT:
  Respond in the format:
  Answer: [copy or paraphrase directly from the document]  
- If the answer is NOT found in the DOCUMENT:
  Respond in the format:
  Answer: The document does not contain this information.

RULES:
- Do NOT use outside knowledge.  
- Do NOT speculate.  
- Do NOT claim the document contains something it does not.  
- Your response MUST strictly follow the formats above.
"""
        user_prompt = f"""{query}"""

        response = self.agent.chat(system_prompt, user_prompt, session_id)
        logger.debug(f"QAAgent response for session {session_id}: {response[:100]}")
        return response
