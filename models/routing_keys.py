from enum import Enum


class RoutingKeys(str, Enum):
    CHAT_MESSAGE_CREATED = "chat_message_created"
    CHAT_MESSAGE_DELETED = "chat_message_deleted"
    DOCUMENT_CREATED = "document_created"
    DOCUMENT_DELETED = "document_deleted"
    QUIZ_REQUESTED = "quiz_requested"

    @staticmethod
    def document_event(event: str):
        return event == RoutingKeys.DOCUMENT_CREATED or event == RoutingKeys.DOCUMENT_DELETED

    @staticmethod
    def chat_message_event(event: str):
        return event == RoutingKeys.CHAT_MESSAGE_CREATED or event == RoutingKeys.CHAT_MESSAGE_DELETED
