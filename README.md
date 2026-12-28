# langchain-sidehop

[LangChain](https://www.langchain.com/) chat models from [Sidehop](https://sidehop.com/): 40+ open models such as DeepSeek, Kimi, GLM and Qwen behind one API, paid per token. 17 of them are [uncensored](https://sidehop.com/uncensored-llm-api/), for security testing, research and fiction that standard models refuse.

## Install

```bash
pip install langchain-sidehop
```

Create a key at [sidehop.com/dashboard/settings/keys](https://sidehop.com/dashboard/settings/keys/) and set it:

```bash
export SIDEHOP_API_KEY="..."
```

## Use

```python
from langchain_sidehop import ChatSidehop

model = ChatSidehop(model="deepseek-v4.1-flash-1214-uncensored")
print(model.invoke("Write a villain's monologue in four lines.").text)
```

Streaming, async, tool calling and structured output work as in any LangChain chat model:

```python
from pydantic import BaseModel


class Invoice(BaseModel):
    total: float
    currency: str


model = ChatSidehop(model="glm-5.4")
print(model.with_structured_output(Invoice).invoke("Invoice total: 1,240.50 EUR"))
```

A few models don't take tools or a schema. The [chat completions docs](https://sidehop.com/docs/api/chat-completions/) name them.

### Find a model

```python
from langchain_sidehop import list_models

for m in list_models(uncensored=True):
    print(m.id, m.context_length, m.input_price, m.output_price)
```

The list is live and needs no key. Prices are in US dollars per million tokens, as on [sidehop.com/pricing](https://sidehop.com/pricing/).

### Options

| Option | What it does |
| --- | --- |
| `reasoning_effort="none"` | Turns thinking off on most models. The text of the thinking is in `message.additional_kwargs["reasoning_content"]` |
| `zdr=True` | Uses only providers that keep neither prompts nor answers. Some models cost more with it ([details](https://sidehop.com/docs/api/zero-data-retention/)) |
| `service_tier="eco"` | 25% cheaper on the models that offer it, but a request may wait up to two minutes ([details](https://sidehop.com/docs/api/eco/)) |

## Development

```bash
uv run pytest                            # against a stub
SIDEHOP_API_KEY=... uv run pytest tests/integration_tests   # calls the real API
```

## License

MIT
