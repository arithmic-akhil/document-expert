import logging
import os
import tempfile
from datetime import datetime
from typing import Optional, List, Literal

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from chat_history import MongoChatHistory

logger = logging.getLogger(__name__)


def create_agent_app(agent, title: str, mongo_url: str, db_name: str) -> FastAPI:
    app = FastAPI(
        title=title,
        description=f"{title} - AI-powered document analysis and question answering",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json"
    )
    
    # Configure max request size - 1GB
    @app.middleware("http")
    async def limit_upload_size(request: Request, call_next):
        if request.method == "POST":
            content_length = request.headers.get("content-length")
            if content_length and int(content_length) > 1073741824:  # 1GB
                return HTTPException(status_code=413, detail="Request entity too large")
        response = await call_next(request)
        return response
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:4000", "http://127.0.0.1:4000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class ChatResponse(BaseModel):
        response: str
        session_id: str

    class MessageData(BaseModel):
        content: str

    class ChatMessage(BaseModel):
        type: Literal["human", "ai"]
        data: MessageData
        created_at: datetime

    class ChatHistoryResponse(BaseModel):
        messages: List[ChatMessage]

    @app.post("/chat", response_model=ChatResponse, tags=["Chat"], summary="Send a message to the document expert", description="Send a message to the document expert for question answering and document analysis. Supports file uploads for document processing.")
    async def chat(
        session_id: str = Form(..., description="Unique session identifier"),
        message: str = Form(..., description="Question or message to send to the agent"),
        files: Optional[List[UploadFile]] = File(None, max_length=1073741824, description="Optional files to upload (PDF, TXT, DOCX, XLSX)"),
    ) -> ChatResponse:
        logger.info(
            f"Received chat request session_id={session_id}, message='{message}'"
        )

        if files:
            for file in files:
                if not file.filename:
                    logger.warning("Skipping unnamed uploaded file")
                    continue

                suffix = os.path.splitext(file.filename)[1]
                allowed_extensions = {".pdf", ".txt", ".docx", ".xlsx", "xls"}
                if suffix.lower() not in allowed_extensions:
                    logger.error(f"Unsupported file type: {suffix}")
                    raise HTTPException(
                        status_code=400, detail=f"File type {suffix} not supported"
                    )

                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    content = await file.read()
                    if not content:
                        logger.warning(
                            f"Uploaded file {file.filename} is empty, skipping"
                        )
                        continue
                    tmp.write(content)
                    tmp_path = tmp.name
                    logger.debug(f"Saved temp file {tmp_path}")

                try:
                    logger.info(f"Processing uploaded file {file.filename}")
                    agent.document_parser.process_document(file_path=tmp_path)
                except Exception as e:
                    logger.exception(f"Error processing file {file.filename}")
                    raise HTTPException(
                        status_code=500,
                        detail=f"Error processing file {file.filename}: {str(e)}",
                    )
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                        logger.debug(f"Removed temp file {tmp_path}")

        try:
            response = agent.get_response(message, session_id=session_id)
            logger.info(f"Generated response for session {session_id}")
            return ChatResponse(response=response, session_id=session_id)
        except Exception as e:
            logger.exception("Error generating response")
            raise HTTPException(
                status_code=500, detail=f"Error generating response: {str(e)}"
            )

    @app.get("/history/{session_id}", response_model=ChatHistoryResponse, tags=["History"], summary="Get chat history", description="Retrieve chat history for a specific session")
    def get_messages(session_id: str):
        logger.info(f"Fetching history for session {session_id}")
        try:
            history = MongoChatHistory(
                session_id=session_id,
                mongo_url=mongo_url,
                db_name=db_name,
            )
            messages = history.messages
            logger.debug(f"Fetched {len(messages)} messages for session {session_id}")

            messages_dict = [
                ChatMessage(
                    type=msg.type,
                    data=MessageData(content=msg.content),
                    created_at=msg.created_at if hasattr(msg, "created_at") else None,
                )
                for msg in messages
            ]
            logger.info(f"Generated response for session {session_id}")
            return ChatHistoryResponse(messages=messages_dict)
        except Exception as e:
            logger.exception("Error fetching messages")
            raise HTTPException(
                status_code=500, detail=f"Error fetching messages: {str(e)}"
            )

    @app.delete("/history/{session_id}", tags=["History"], summary="Clear chat history", description="Clear all chat history for a specific session")
    def clear_messages(session_id: str):
        logger.info(f"Clearing history for session {session_id}")
        try:
            history = MongoChatHistory(
                session_id=session_id,
                mongo_url=mongo_url,
                db_name=db_name,
            )
            history.clear()
            logger.info(f"Cleared messages for session {session_id}")
            return {
                "message": f"Messages for session '{session_id}' cleared successfully."
            }
        except Exception as e:
            logger.exception("Error clearing messages")
            raise HTTPException(
                status_code=500, detail=f"Error clearing messages: {str(e)}"
            )

    return app
