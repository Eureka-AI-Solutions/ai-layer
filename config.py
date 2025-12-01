import os
from dotenv import load_dotenv

load_dotenv()

RABBITMQ_URL = os.getenv("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
RABBITMQ_EXCHANGE = os.getenv("RABBITMQ_EXCHANGE", "chat_events")
RABBITMQ_ROUTING_KEY = os.getenv("RABBITMQ_ROUTING_KEY", "chat.message.#")
RABBITMQ_QUEUE = os.getenv("RABBITMQ_QUEUE", "chat_events_queue")

GO_API_URL = os.getenv("GO_API_URL", "http://localhost:8080/api/v1/service")
GO_API_KEY = os.getenv("GO_API_KEY")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DATABASE_URL = os.getenv("DATABSE_URL", "postgresql://postgres:postgres@localhost:5432/api")
HF_TOKEN = os.getenv("HF_TOKEN")