"""LangChain's standard unit tests."""

from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_sidehop import ChatSidehop


class TestChatSidehopUnit(ChatModelUnitTests):
    @property
    def chat_model_class(self):
        return ChatSidehop

    @property
    def chat_model_params(self):
        return {"model": "glm-5.3", "api_key": "sk-test"}

    @property
    def init_from_env_params(self):
        return (
            {"SIDEHOP_API_KEY": "sk-env", "SIDEHOP_API_BASE": "https://example.com/v1"},
            {"model": "glm-5.3"},
            {"api_key": "sk-env", "api_base": "https://example.com/v1"},
        )
