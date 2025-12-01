from app.api.api_client import api_client


async def send_chunk(data):
    try:
        await api_client.post("/stream/chunk", data)
    except Exception as e:
        print(f"Error sending chunk: {e}")


async def save_complete_message(data):
    try:
        await api_client.post("/message/complete", data)
    except Exception as e:
        print(f"Error saving message: {e}")


async def update_chat_title(chat_session_id, title):
    try:
        await api_client.patch(f"/chat/{chat_session_id}/update-title", {"title": title})
    except Exception as e:
        print(f"Error updating chat title: {e}")


async def get_chat_session(chat_session_id):
    try:
        return await api_client.get(f"/chat/{chat_session_id}")
    except Exception as e:
        print(f"Error getting chat session: {e}")
        return None


async def is_document_processed(chat_session_id, document_id):
    try:
        await api_client.get(
            "/processed-document",
            params={"session_id": chat_session_id, "document_id": document_id},
        )
        return True
    except Exception as e:
        return False


async def post_processed_document(chat_session_id, document_id):
    try:
        payload = {"document_id": document_id, "session_id": chat_session_id}
        await api_client.post("/processed-document", payload)
    except Exception as e:
        print(f"Error posting processed document: {e}")
