import os
import re
import time

from openai import OpenAI
from scipy.special import comb

from rtl_harness.multimodal.context import active_attachments
from rtl_harness.multimodal.message_builder import build_user_content
from rtl_harness.core.sampling import llm_sampling_config
from token_tracker import log_token_usage
from rtl_harness.core.model_config import get_profile


EMPTY_RESPONSE_RETRIES = 2

def _required_env(name):
    value = os.environ.get(name)
    if value:
        return value
    raise RuntimeError(
        f"Missing required environment variable {name}. "
        "Copy .env.example, set the key locally, and do not commit secrets."
    )


def _is_empty_response(text):
    return text is None or not str(text).strip()


def _append_empty_recovery(prompt, attempt):
    return (
        prompt
        + "\n\n[Recovery instruction]\n"
        + f"Your previous response attempt {attempt} was empty or unusable. "
        + "Return the required answer now. If code is requested, return one complete fenced Verilog code block. "
        + "If JSON is requested, return one complete fenced JSON code block. Do not return an empty message.\n"
    )


def _finish_reason(response):
    if not getattr(response, "choices", None):
        return ""
    return getattr(response.choices[0], "finish_reason", "") or ""


def _choice_content(response):
    if not getattr(response, "choices", None):
        return ""
    message = response.choices[0].message
    return getattr(message, "content", "") or ""


def _is_gemini_model(model):
    normalized = str(model).lower()
    return normalized.startswith("gemini-") or normalized.startswith("google/gemini-")


def _user_content(prompt, model):
    if _is_gemini_model(model) and active_attachments():
        return build_user_content(prompt)
    return prompt


def _openrouter_model_name(model):
    profile = get_profile(model)
    if profile is not None:
        return profile.model_id
    if str(model).lower().startswith("gemini-"):
        return f"google/{model}"
    return model


def _openrouter_client():
    return OpenAI(
        api_key=_required_env("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
    )


def _client_for_model(model):
    profile = get_profile(model)
    if profile is not None and profile.backend == "stub":
        from rtl_harness.core.stub_llm import StubClient

        return StubClient(), False
    if profile is not None:
        return (
            OpenAI(
                base_url=profile.base_url,
                api_key=profile.api_key(),
                timeout=profile.request_timeout_s,
            ),
            False,
        )
    if model in {"gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o", "gpt-5", "gpt-4-turbo"}:
        return OpenAI(api_key=_required_env("OPENAI_API_KEY")), False
    if model == "llama3.1:8b":
        return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"), False
    if (
        _is_gemini_model(model)
        or model in {"deepseek-r1", "deepseek-v4-flash", "claude-sonnet-4", "claude-sonnet-4.6"}
    ):
        return _openrouter_client(), True
    return _openrouter_client(), True


_CTX_RE = re.compile(r"maximum context length is (\d+) tokens.*?\((\d+) in the messages", re.S)


def _create_completion(client, request_kwargs):
    """chat.completions.create, retrying once with a smaller max_tokens when a
    local vLLM server refuses prompt + max_tokens > context. vLLM 0.8.5 refuses
    such requests; newer vLLM shortened max_tokens itself, so this keeps both
    engines behaving the same."""
    try:
        return client.chat.completions.create(**request_kwargs)
    except Exception as exc:  # openai.BadRequestError
        m = _CTX_RE.search(str(exc))
        if not m:
            raise
        room = int(m.group(1)) - int(m.group(2)) - 8
        if room < 64:
            raise
        print(f"[LLM context] prompt {m.group(2)} tokens; max_tokens lowered to {room}")
        return client.chat.completions.create(**{**request_kwargs, "max_tokens": room})


def _over_task_cost_cap():
    """TASK_COST_CAP_USD (env) stops paid calls for the current task once its
    spend passes the cap; the task then fails. Used for memory-bank building."""
    cap = os.environ.get("TASK_COST_CAP_USD")
    if not cap:
        return False
    from token_tracker import current_task_usd, _state

    # the lesson-writing call after a pass is cheap and is the point of the run
    if getattr(_state, "context", {}).get("phase") == "insight":
        return False
    spent = current_task_usd()
    if spent >= float(cap):
        print(f"[cost cap] task spend ${spent:.3f} >= ${float(cap):.3f}; skipping LLM call")
        return True
    return False


def askLLM(prompt, mymodel):
    if _over_task_cost_cap():
        return ""
    client, is_openrouter = _client_for_model(mymodel)
    current_prompt = prompt
    for attempt in range(EMPTY_RESPONSE_RETRIES + 1):
        request_kwargs = {
            "model": _openrouter_model_name(mymodel),
            "messages": [
                {
                    "role": "system",
                    "content": "You are a Verilog RTL designer that only writes code using correct Verilog syntax based on the task definition.",
                },
                {"role": "user", "content": _user_content(current_prompt, mymodel)},
            ],
            **llm_sampling_config(),
        }
        if is_openrouter:
            request_kwargs["extra_body"] = {
                "provider": {
                    "ignore": ["deepinfra/fp4", "morph"],
                }
            }
        started = time.monotonic()
        response = _create_completion(client, request_kwargs)
        log_token_usage(
            model=mymodel,
            usage=getattr(response, "usage", None),
            seconds=time.monotonic() - started,
            finish_reason=_finish_reason(response),
        )
        content = _choice_content(response)
        if not _is_empty_response(content):
            return content
        print(f"[LLM empty response] askLLM attempt {attempt + 1}/{EMPTY_RESPONSE_RETRIES + 1}")
        current_prompt = _append_empty_recovery(prompt, attempt + 1)
    return ""


def askLLM_with_history(prompt, history, mymodel):
    if _over_task_cost_cap():
        return ""
    client, is_openrouter = _client_for_model(mymodel)
    current_prompt = prompt
    for attempt in range(EMPTY_RESPONSE_RETRIES + 1):
        request_kwargs = {
            "model": _openrouter_model_name(mymodel),
            "messages": history
            + [{"role": "user", "content": _user_content(current_prompt, mymodel)}],
            **llm_sampling_config(),
        }
        if is_openrouter:
            request_kwargs["extra_body"] = {
                "provider": {
                    "ignore": ["deepinfra/fp4", "morph"],
                }
            }
        started = time.monotonic()
        response = _create_completion(client, request_kwargs)
        log_token_usage(
            model=mymodel,
            usage=getattr(response, "usage", None),
            phase="history",
            seconds=time.monotonic() - started,
            finish_reason=_finish_reason(response),
        )
        content = _choice_content(response)
        if not _is_empty_response(content):
            return content
        print(f"[LLM empty response] askLLM_with_history attempt {attempt + 1}/{EMPTY_RESPONSE_RETRIES + 1}")
        current_prompt = _append_empty_recovery(prompt, attempt + 1)
    return ""


def extract_code(text):
    pattern = r"```(?:\w+)?\s*([\s\S]*?)```"
    matches = re.findall(pattern, text)
    return [m.strip() for m in matches]


def cal_atk(dic_list, n, k):
    sum_list = []
    for design in dic_list.keys():
        c = dic_list[design]["syntax_success"]
        sum_list.append(1 - comb(n - c, k) / comb(n, k))
    sum_list.append(0)
    syntax_passk = sum(sum_list) / len(sum_list)

    sum_list = []
    for design in dic_list.keys():
        c = dic_list[design]["func_success"]
        sum_list.append(1 - comb(n - c, k) / comb(n, k))
    sum_list.append(0)
    func_passk = sum(sum_list) / len(sum_list)
    print(f"syntax pass@{k}: {syntax_passk},   func pass@{k}: {func_passk}")
