import os
from google import genai
from mcp.server.fastmcp import FastMCP

# MCPサーバーの設定
mcp = FastMCP("Gemini-MCP")

# 環境変数からGeminiのAPIキーを読み込む
API_KEY = os.environ.get("GEMINI_API_KEY")

@mcp.tool()
def ask_gemini(prompt: str) -> str:
    """Geminiに質問を投げて回答を受け取ります。"""
    if not API_KEY:
        return "エラー: GEMINI_API_KEY が設定されていません。"
    
    client = genai.Client(api_key=API_KEY)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    # Museから接続できるStreamable HTTP方式で起動
    app = mcp.streamable_http_app()
    uvicorn.run(app, host="0.0.0.0", port=port)
