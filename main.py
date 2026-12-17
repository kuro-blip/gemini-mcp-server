import os
from google import genai
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

port = int(os.environ.get("PORT", "10000"))

mcp = FastMCP(
    "Gemini",
    host="0.0.0.0",
    port=port,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=False,
    ),
)


def _get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set")
    return genai.Client(api_key=api_key)


@mcp.tool()
def ask_gemini(prompt: str, model: str = "gemini-3.5-flash-lite") -> str:
    """Ask Gemini a question or send a prompt and return the response text."""
    client = _get_client()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )
    return response.text or ""


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
