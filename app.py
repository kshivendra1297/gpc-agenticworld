# app.py
import gradio as gr
import os
import time
import json
import logging
import base64
from typing import List, Tuple, Dict, Any

# Import AdkApp and Agent from Vertex AI SDK
from vertexai.preview.reasoning_engines import AdkApp
import vertexai # Required for vertexai.init
from google.adk.agents import Agent, LlmAgent # Ensure these are imported if you need to define agents in app.py
from google.adk.tools import FunctionTool, google_search #, Google Search # Ensure tools are imported

# Import the orchestrator agent defined in agent_definitions.py
from agent import gpc_orchestrator_agent

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Google Cloud Project Configuration ---
# Set these environment variables in Cloud Run deployment
GOOGLE_CLOUD_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "agenticai-466916") # Replace with your project ID
GOOGLE_CLOUD_LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1") # Choose your region
APP_NAME = "global-product-catalog-agent"

# Initialize Vertex AI
# This is crucial for AdkApp to authenticate and operate within your GCP project.
try:
    vertexai.init(project=GOOGLE_CLOUD_PROJECT, location=GOOGLE_CLOUD_LOCATION)
    logging.info(f"Vertex AI initialized for project {GOOGLE_CLOUD_PROJECT} in {GOOGLE_CLOUD_LOCATION}")
except Exception as e:
    logging.error(f"Failed to initialize Vertex AI: {e}. Ensure GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION are set correctly and Vertex AI API is enabled.")
    # Exit or handle gracefully if Vertex AI initialization fails (e.g., for local testing without proper setup)


# Initialize the AdkApp with your orchestrator agent
# AdkApp handles session management and orchestrates agent/tool calls
try:
    adk_app = AdkApp(
        agent=gpc_orchestrator_agent,
        enable_tracing=True, # Uncomment for detailed traces in Cloud Trace
    )
    logging.info(f"ADK App '{APP_NAME}' initialized with TravelOrchestratorAgent.")
except Exception as e:
    logging.error(f"Failed to initialize AdkApp: {e}")
    adk_app = None # Set to None to prevent further errors if initialization failed

# --- Gradio Interface Logic ---
async def respond(message: str, chat_history: List[Tuple[str, str]], session_info: dict) -> Tuple[str, dict]:
    """
    Processes user messages and generates a response using the ADK App.
    Args:
        message (str): The current user message.
        chat_history (List[Tuple[str, str]]): The history of the chat.
            Each tuple contains (user_message, bot_response).
    Returns:
        str: Agent response as string for the textbox.
    """
    if adk_app is None:
        return "ADK Agent is not initialized. Please check server logs for errors.", session_info

    user_id = session_info.get("user_id")
    session_id = session_info.get("session_id")
    
    message = message.get('text', 'Hi')

    bot_message_parts = []
    try:
        # # Create a new session or retrieve an existing one
        # session = await adk_app.async_create_session(user_id=user_id)
        # logging.info(f"ADK session created/retrieved: {session.id} for user {user_id}")

        if not user_id or not session_id:
            user_id = f"user-{base64.urlsafe_b64encode(os.urandom(6)).decode('utf-8')}"
            session = await adk_app.async_create_session(user_id=user_id)
            session_id = session.id
            session_info["user_id"] = user_id
            session_info["session_id"] = session_id
            logging.info(f"Created new ADK session {session_id} for user {user_id}")
        else:
            logging.info(f"Reusing ADK session {session_id} for user {user_id}")

        # Stream the query to the ADK App
        # ADK's stream_query returns events, which can include text, tool calls, etc.
        # We'll just collect text for now.
        async for event in adk_app.async_stream_query(user_id=user_id, session_id=session_id, message=message):
            logging.info(f"Received event: {event}")
            if event.get("content") and event["content"].get("parts"):
                for part in event["content"]["parts"]:
                    if "text" in part:
                        bot_message_parts.append(part["text"])

            if event.get("tool_code_call"):
                logging.info(f"Tool called: {event['tool_code_call']['name']} with args: {event['tool_code_call']['kwargs']}")

            elif event.get("tool_code_result"):
                logging.info(f"Tool result: {event['tool_code_result']['json_value']}")

        bot_message = "".join(bot_message_parts) if bot_message_parts else "No response from agent."
        logging.info(f"Received response from ADK App: {bot_message}")

    except Exception as e:
        logging.error(f"Error calling ADK App: {e}")
        bot_message = f"Sorry, I'm having trouble with the ADK agent right now: {e}"

    
    return bot_message, session_info


theme = gr.themes.Soft(
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    radius_size="lg",
    spacing_size="lg"
)

css_chat_ui = """
    .gr-chat-interface {
        height: 90vh !important;
        max-height: 90vh !important;
        display: flex;
        flex-direction: column;
    }

    .gr-chat-interface .overflow-y-auto {
        max-height: 70vh !important;  /* this is the message list */
    }

    .gr-chat-interface textarea {
        min-height: 60px;
    }
    """
# Create the Gradio ChatInterface
with gr.Blocks() as demo:
    session_state = gr.State({"user_id": None, "session_id": None})
    gr.ChatInterface(
        fn=respond,
        title="Global Product Catalog Agent",
        type="messages",
        multimodal=True,
        description="This is a multi agent solution to help you understand your product data persists at gpc/gdl layer",
        theme=theme,
        css=css_chat_ui,
        additional_inputs=[session_state],
        additional_outputs=[session_state],
        save_history=True
    )

# Launch the Gradio app
if __name__ == "__main__":
    import asyncio # Ensure asyncio is imported for async functions
    logging.info("Starting Gradio application...")
    port = int(os.environ.get("PORT", 8080))
    demo.launch(show_error=True, server_name="0.0.0.0", server_port=8080) #
    logging.info(f"Gradio application launched on port {port}")