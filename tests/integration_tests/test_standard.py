"""LangChain's standard integration tests. They call the real API."""

import pytest
from langchain_tests.integration_tests import ChatModelIntegrationTests

from langchain_sidehop import ChatSidehop, list_models


class TestChatSidehopIntegration(ChatModelIntegrationTests):
    @property
    def chat_model_class(self):
        return ChatSidehop

    @property
    def chat_model_params(self):
        return {"model": "deepseek-v4.1-flash-1214", "reasoning_effort": "none"}


class TestUncensored(TestChatSidehopIntegration):
    @property
    def chat_model_params(self):
        return {
            "model": "deepseek-v4.1-flash-1214-uncensored",
            "reasoning_effort": "none",
        }


def test_zero_data_retention():
    model = ChatSidehop(
        model="deepseek-v4.1-flash-1214-uncensored",
        reasoning_effort="none",
        max_tokens=20,
        zdr=True,
        include_response_headers=True,
    )
    message = model.invoke("Say hi")
    assert message.response_metadata["headers"]["x-zero-data-retention"] == "true"


def test_thinking_is_returned():
    model = ChatSidehop(model="glm-5.3", max_tokens=1000)
    assert model.invoke("What is 17 * 23?").additional_kwargs["reasoning_content"]


@pytest.mark.parametrize("uncensored", [True, False])
def test_list_models(uncensored):
    assert list_models(uncensored=uncensored)
