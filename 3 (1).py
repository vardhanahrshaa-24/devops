"""
Minimal Ollama Llama FastAPI Server
===================================
Simple API to run Llama model via Ollama on local network.

Usage:
    pip install -r requirements.txt
    python main.py

Endpoints:
    GET  /health     - Health check
    POST /chat       - Chat completion
    POST /generate   - Text generation
    WS   /ws         - WebSocket chat
"""

import os
import json
import time
import uuid
import asyncio
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from threading import Lock

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import uvicorn


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    # ========================================
    # 🔧 CONFIGURE YOUR STATIC IP HERE
    # ========================================
    HOST: str = os.getenv("HOST", "172.16.16.103")  # <-- CHANGE TO YOUR STATIC IP
    PORT: int = int(os.getenv("PORT", "8000"))

    # Ollama settings
    OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    MODEL: str = os.getenv("MODEL", "llama3.2")

    # Model parameters
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    CONTEXT_WINDOW: int = 8192
    REQUEST_TIMEOUT: int = 120

    # Circuit breaker
    MAX_FAILURES: int = 5
    CIRCUIT_TIMEOUT: int = 30


CFG = Config()


# ============================================================================
# OLLAMA CLIENT WITH CIRCUIT BREAKER
# ============================================================================

class OllamaClient:
    """Ollama client with retry and circuit breaker"""

    def __init__(self):
        self.base_url = CFG.OLLAMA_URL
        self.model = CFG.MODEL
        self._failure_count = 0
        self._circuit_open_until = 0
        self._lock = Lock()
        self._is_healthy = False

    def _is_circuit_open(self) -> bool:
        with self._lock:
            if self._circuit_open_until > time.time():
                return True
            if self._circuit_open_until > 0:
                print("🔄 Circuit breaker closing, retrying...")
                self._circuit_open_until = 0
                self._failure_count = 0
            return False

    def _record_failure(self):
        with self._lock:
            self._failure_count += 1
            if self._failure_count >= CFG.MAX_FAILURES:
                self._circuit_open_until = time.time() + CFG.CIRCUIT_TIMEOUT
                print(f"⚠️ Circuit breaker opened for {CFG.CIRCUIT_TIMEOUT}s")

    def _record_success(self):
        with self._lock:
            self._failure_count = 0

    async def health_check(self) -> bool:
        """Check if Ollama is available"""
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self.base_url}/api/tags", timeout=5.0)
                self._is_healthy = resp.status_code == 200
                if self._is_healthy:
                    self._record_success()
                return self._is_healthy
        except Exception:
            self._is_healthy = False
            return False

    @property
    def is_healthy(self) -> bool:
        return self._is_healthy

    async def chat(self, messages: List[Dict], stream: bool = False) -> Any:
        """Send chat request to Ollama"""
        if self._is_circuit_open():
            raise HTTPException(503, "Service temporarily unavailable")

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": CFG.TEMPERATURE,
                "top_p": CFG.TOP_P,
                "num_ctx": CFG.CONTEXT_WINDOW
            }
        }

        try:
            async with httpx.AsyncClient() as client:
                if stream:
                    return self._stream_response(client, payload)
                else:
                    resp = await client.post(
                        f"{self.base_url}/api/chat",
                        json=payload,
                        timeout=CFG.REQUEST_TIMEOUT
                    )
                    if resp.status_code == 200:
                        self._record_success()
                        return resp.json()
                    else:
                        self._record_failure()
                        raise HTTPException(resp.status_code, resp.text)
        except httpx.TimeoutException:
            self._record_failure()
            raise HTTPException(504, "Request timeout")
        except Exception as e:
            self._record_failure()
            raise HTTPException(500, str(e))

    async def _stream_response(self, client: httpx.AsyncClient, payload: dict):
        """Stream response from Ollama"""
        async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=CFG.REQUEST_TIMEOUT
        ) as resp:
            async for line in resp.aiter_lines():
                if line:
                    yield f"data: {line}\n\n"
        yield "data: [DONE]\n\n"

    async def generate(self, prompt: str, stream: bool = False) -> Any:
        """Generate text from prompt"""
        if self._is_circuit_open():
            raise HTTPException(503, "Service temporarily unavailable")

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": CFG.TEMPERATURE,
                "top_p": CFG.TOP_P,
                "num_ctx": CFG.CONTEXT_WINDOW
            }
        }

        try:
            async with httpx.AsyncClient() as client:
                if stream:
                    return self._stream_generate(client, payload)
                else:
                    resp = await client.post(
                        f"{self.base_url}/api/generate",
                        json=payload,
                        timeout=CFG.REQUEST_TIMEOUT
                    )
                    if resp.status_code == 200:
                        self._record_success()
                        return resp.json()
                    else:
                        self._record_failure()
                        raise HTTPException(resp.status_code, resp.text)
        except httpx.TimeoutException:
            self._record_failure()
            raise HTTPException(504, "Request timeout")
        except Exception as e:
            self._record_failure()
            raise HTTPException(500, str(e))

    async def _stream_generate(self, client: httpx.AsyncClient, payload: dict):
        """Stream generation from Ollama"""
        async with client.stream(
                "POST",
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=CFG.REQUEST_TIMEOUT
        ) as resp:
            async for line in resp.aiter_lines():
                if line:
                    yield f"data: {line}\n\n"
        yield "data: [DONE]\n\n"


# Global client
ollama = OllamaClient()

# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(
    title="Llama API Server",
    description="Simple Ollama Llama API for local network",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


class GenerateRequest(BaseModel):
    prompt: str
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint with basic info"""
    return {
        "service": "Llama API Server",
        "model": CFG.MODEL,
        "ollama_url": CFG.OLLAMA_URL,
        "endpoints": {
            "health": "/health",
            "chat": "/chat",
            "generate": "/generate",
            "websocket": "/ws"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint"""
    ollama_ok = await ollama.health_check()
    return {
        "status": "healthy" if ollama_ok else "degraded",
        "ollama": ollama_ok,
        "model": CFG.MODEL,
        "timestamp": time.time()
    }


@app.get("/models")
async def list_models():
    """List available models"""
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{CFG.OLLAMA_URL}/api/tags", timeout=10.0)
            if resp.status_code == 200:
                return resp.json()
            raise HTTPException(resp.status_code, "Failed to fetch models")
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/chat")
async def chat(request: ChatRequest):
    """Chat completion endpoint"""
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    if request.stream:
        return StreamingResponse(
            ollama._stream_response(httpx.AsyncClient(), {
                "model": CFG.MODEL,
                "messages": messages,
                "stream": True,
                "options": {
                    "temperature": request.temperature or CFG.TEMPERATURE,
                    "top_p": CFG.TOP_P
                }
            }),
            media_type="text/event-stream"
        )

    result = await ollama.chat(messages, stream=False)
    return result


@app.post("/generate")
async def generate(request: GenerateRequest):
    """Text generation endpoint"""
    if request.stream:
        return StreamingResponse(
            ollama._stream_generate(httpx.AsyncClient(), {
                "model": CFG.MODEL,
                "prompt": request.prompt,
                "stream": True,
                "options": {
                    "temperature": request.temperature or CFG.TEMPERATURE,
                    "top_p": CFG.TOP_P
                }
            }),
            media_type="text/event-stream"
        )

    result = await ollama.generate(request.prompt, stream=False)
    return result


# ============================================================================
# WEBSOCKET ENDPOINT
# ============================================================================

class ConnectionManager:
    """Manage WebSocket connections"""

    def __init__(self):
        self.connections: Dict[str, WebSocket] = {}

    async def connect(self, ws: WebSocket, client_id: str):
        await ws.accept()
        self.connections[client_id] = ws
        print(f"✅ Client connected: {client_id}")

    async def disconnect(self, client_id: str):
        if client_id in self.connections:
            del self.connections[client_id]
        print(f"🔌 Client disconnected: {client_id}")

    async def send(self, client_id: str, data: dict):
        if client_id in self.connections:
            await self.connections[client_id].send_json(data)


manager = ConnectionManager()


@app.websocket("/ws/{client_id}")
async def websocket_chat(websocket: WebSocket, client_id: str):
    """WebSocket endpoint for real-time chat"""
    await manager.connect(websocket, client_id)

    conversation = []

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type", "chat")

            if msg_type == "chat":
                user_msg = data.get("message", "").strip()
                if not user_msg:
                    continue

                # Add to conversation
                conversation.append({"role": "user", "content": user_msg})

                # Send thinking status
                await manager.send(client_id, {
                    "type": "status",
                    "status": "thinking"
                })

                try:
                    # Get response from Ollama
                    result = await ollama.chat(conversation, stream=False)
                    ai_response = result.get("message", {}).get("content", "")

                    # Add to conversation
                    conversation.append({"role": "assistant", "content": ai_response})

                    # Send response
                    await manager.send(client_id, {
                        "type": "response",
                        "message": ai_response
                    })
                except Exception as e:
                    await manager.send(client_id, {
                        "type": "error",
                        "message": str(e)
                    })

            elif msg_type == "clear":
                conversation = []
                await manager.send(client_id, {
                    "type": "cleared"
                })

            elif msg_type == "ping":
                await manager.send(client_id, {"type": "pong"})

    except WebSocketDisconnect:
        await manager.disconnect(client_id)


# ============================================================================
# SIMPLE WEB UI
# ============================================================================

HTML_UI = """
<!DOCTYPE html>
<html>
<head>
    <title>Llama Chat</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: system-ui, sans-serif; 
            background: #1a1a2e; 
            color: #eee; 
            height: 100vh;
            display: flex;
            flex-direction: column;
        }
        .header { 
            background: #16213e; 
            padding: 20px; 
            text-align: center;
            border-bottom: 2px solid #0f3460;
        }
        .header h1 { color: #e94560; }
        .chat-container { 
            flex: 1; 
            overflow-y: auto; 
            padding: 20px;
            max-width: 900px;
            margin: 0 auto;
            width: 100%;
        }
        .message { 
            margin: 15px 0; 
            padding: 15px 20px; 
            border-radius: 15px; 
            max-width: 80%;
            line-height: 1.6;
        }
        .user { 
            background: #0f3460; 
            margin-left: auto; 
            border-bottom-right-radius: 5px;
        }
        .assistant { 
            background: #1a1a2e; 
            border: 1px solid #0f3460;
            border-bottom-left-radius: 5px;
        }
        .input-area { 
            background: #16213e; 
            padding: 20px; 
            display: flex; 
            gap: 10px;
            border-top: 2px solid #0f3460;
        }
        input { 
            flex: 1; 
            padding: 15px 20px; 
            border: none; 
            border-radius: 25px; 
            background: #1a1a2e;
            color: #eee;
            font-size: 16px;
        }
        input:focus { outline: 2px solid #e94560; }
        button { 
            padding: 15px 30px; 
            border: none; 
            border-radius: 25px; 
            background: #e94560; 
            color: white; 
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
        }
        button:hover { background: #c73e54; }
        button:disabled { background: #555; cursor: not-allowed; }
        .status { 
            text-align: center; 
            padding: 10px; 
            color: #888; 
            font-style: italic;
        }
        .clear-btn {
            background: #333;
            padding: 10px 20px;
        }
        .clear-btn:hover { background: #444; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🦙 Llama Chat</h1>
        <p style="color: #888; margin-top: 5px;">Model: """ + CFG.MODEL + """</p>
    </div>

    <div class="chat-container" id="chat"></div>

    <div class="input-area">
        <button class="clear-btn" onclick="clearChat()">Clear</button>
        <input type="text" id="input" placeholder="Type your message..." onkeypress="if(event.key==='Enter')send()">
        <button id="sendBtn" onclick="send()">Send</button>
    </div>

    <script>
        const clientId = 'client_' + Date.now();
        const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        const ws = new WebSocket(`${protocol}//${location.host}/ws/${clientId}`);

        ws.onopen = () => addStatus('Connected to Llama');
        ws.onclose = () => addStatus('Disconnected - Refresh to reconnect');

        ws.onmessage = (e) => {
            const data = JSON.parse(e.data);
            if (data.type === 'response') {
                addMessage(data.message, 'assistant');
                document.getElementById('sendBtn').disabled = false;
            } else if (data.type === 'status') {
                addStatus('Thinking...');
            } else if (data.type === 'error') {
                addStatus('Error: ' + data.message);
                document.getElementById('sendBtn').disabled = false;
            } else if (data.type === 'cleared') {
                document.getElementById('chat').innerHTML = '';
                addStatus('Chat cleared');
            }
        };

        function send() {
            const input = document.getElementById('input');
            const msg = input.value.trim();
            if (!msg) return;

            addMessage(msg, 'user');
            ws.send(JSON.stringify({type: 'chat', message: msg}));
            input.value = '';
            document.getElementById('sendBtn').disabled = true;
        }

        function clearChat() {
            ws.send(JSON.stringify({type: 'clear'}));
        }

        function addMessage(text, role) {
            const chat = document.getElementById('chat');
            const div = document.createElement('div');
            div.className = 'message ' + role;
            div.textContent = text;
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;

            // Remove status messages
            document.querySelectorAll('.status').forEach(el => el.remove());
        }

        function addStatus(text) {
            document.querySelectorAll('.status').forEach(el => el.remove());
            const chat = document.getElementById('chat');
            const div = document.createElement('div');
            div.className = 'status';
            div.textContent = text;
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
        }
    </script>
</body>
</html>
"""


@app.get("/ui", response_class=HTMLResponse)
async def web_ui():
    """Simple web chat UI"""
    return HTML_UI


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🦙 LLAMA API SERVER")
    print("=" * 60)
    print(f"\n📡 Host: {CFG.HOST}")
    print(f"🔌 Port: {CFG.PORT}")
    print(f"🤖 Model: {CFG.MODEL}")
    print(f"🔗 Ollama: {CFG.OLLAMA_URL}")
    print(f"\n🌐 API:  http://{CFG.HOST}:{CFG.PORT}")
    print(f"💬 Chat: http://{CFG.HOST}:{CFG.PORT}/ui")
    print(f"📋 Docs: http://{CFG.HOST}:{CFG.PORT}/docs")
    print("\n" + "=" * 60 + "\n")

    uvicorn.run(app, host=CFG.HOST, port=CFG.PORT)