import json
import json5
import importlib.util
import os
import re
import copy
import time
import random
import datetime
from typing import Dict, List, Optional, Union

from openai import OpenAI, APIError, APIConnectionError, APITimeoutError
from transformers import AutoTokenizer
from qwen_agent.agents.fncall_agent import FnCallAgent
from qwen_agent.llm import BaseChatModel
from qwen_agent.llm.schema import Message
from qwen_agent.tools import BaseTool
from .prompt import SYSTEM_PROMPT, TOOLS
from .multimodal import (
    build_user_message,
    flatten_messages_for_tokenization,
    runtime_multimodal_error,
)

from .tool_search import *
from .tool_visit import *
from .tool_python import *

MAX_LLM_CALL_PER_RUN = int(os.getenv('MAX_LLM_CALL_PER_RUN', 100))

TOOL_CLASS = [
    Visit(),
    Search(),
    PythonInterpreter(),
]
TOOL_MAP = {tool.name: tool for tool in TOOL_CLASS}

regex_pattern = r'[\s\S]*<\/think>'
TEXT_TOOL_CALL_RE = re.compile(
    r'<tool_call>\s*(.*?)\s*</tool_call>', re.IGNORECASE | re.DOTALL
)
TEXT_FUNCTION_RE = re.compile(
    r'<function=([A-Za-z_][A-Za-z0-9_.-]*)>\s*(.*?)\s*</function>',
    re.IGNORECASE | re.DOTALL,
)
TEXT_PARAMETER_RE = re.compile(
    r'<parameter=([A-Za-z_][A-Za-z0-9_.-]*)>\s*(.*?)\s*</parameter>',
    re.IGNORECASE | re.DOTALL,
)
HARMONY_TOOL_CALL_RE = re.compile(
    r'(?:<\|start\|>assistant)?<\|channel\|>(?:analysis|commentary)\s+'
    r'to=functions\.([A-Za-z_][A-Za-z0-9_.-]*)(?:\s+code)?'
    r'<\|message\|>(.*?)<\|call\|>',
    re.DOTALL,
)
HARMONY_ANALYSIS_RE = re.compile(
    r'(?:<\|start\|>assistant)?<\|channel\|>analysis<\|message\|>'
    r'(.*?)(?:<\|end\|>|$)',
    re.DOTALL,
)
HARMONY_FINAL_RE = re.compile(
    r'(?:<\|start\|>assistant)?<\|channel\|>final<\|message\|>'
    r'(.*?)(?=<\|(?:return|end)\|>|$)',
    re.DOTALL,
)


def today_date():
    return datetime.date.today().strftime("%Y-%m-%d")


def _extract_reasoning(msg):
    """Return (field_name, value) preserving which reasoning field the provider used.

    Different OpenAI-compatible backends emit the chain-of-thought under different
    keys: vLLM/qwen3-parser, DeepSeek and Moonshot use `reasoning_content`; some
    others use `reasoning`. We keep the original field name so any downstream
    consumer that round-trips messages back to the API sees the same shape the
    provider originally produced.
    """
    if getattr(msg, "reasoning_content", None) is not None:
        return ("reasoning_content", msg.reasoning_content)
    if getattr(msg, "reasoning", None) is not None:
        return ("reasoning", msg.reasoning)
    return ("reasoning", "")


def _serialize_native_tool_calls(tool_calls):
    return [
        {
            "type": getattr(tool, "type", "function"),
            "id": tool.id,
            "function": {
                "name": tool.function.name,
                "arguments": tool.function.arguments,
            },
        }
        for tool in (tool_calls or [])
    ]


def _text_parameter_value(name: str, raw: str):
    """Preserve XML text as a string, except protocol-supported array fields."""
    value = raw.strip()
    if name.lower() != "code" and value.startswith("[") and value.endswith("]"):
        try:
            parsed = json5.loads(value)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return value


def parse_text_tool_calls(content: str, round_index: int):
    """Parse fallback XML calls when an endpoint emits no native tool calls.

    Return ``(calls, None)`` when parsing succeeds, ``([], None)`` when no text
    tool marker exists, and ``([], reason)`` when a marker exists but is
    malformed. Native calls are handled by the caller and always take priority.
    """
    text = content or ""
    marker_present = "<tool_call" in text.lower() or "</tool_call" in text.lower()
    if not marker_present:
        return [], None

    open_count = len(re.findall(r'<tool_call>', text, re.IGNORECASE))
    close_count = len(re.findall(r'</tool_call>', text, re.IGNORECASE))
    blocks = TEXT_TOOL_CALL_RE.findall(text)
    if open_count == 0 or open_count != close_count or len(blocks) != open_count:
        return [], "unbalanced <tool_call> tags"

    calls = []
    for call_index, block in enumerate(blocks):
        function_match = TEXT_FUNCTION_RE.fullmatch(block.strip())
        if function_match is None:
            return [], f"call {call_index + 1} must contain exactly one <function=name> block"
        function_name, function_body = function_match.groups()
        parameter_matches = list(TEXT_PARAMETER_RE.finditer(function_body))
        if not parameter_matches:
            return [], f"call {call_index + 1} has no parameters"
        residue = TEXT_PARAMETER_RE.sub("", function_body).strip()
        if residue:
            return [], f"call {call_index + 1} contains malformed parameter markup"

        arguments = {}
        for parameter_match in parameter_matches:
            parameter_name, raw_value = parameter_match.groups()
            if parameter_name in arguments:
                return [], f"call {call_index + 1} repeats parameter {parameter_name!r}"
            arguments[parameter_name] = _text_parameter_value(parameter_name, raw_value)
        calls.append({
            "type": "function",
            "id": f"text_tool_call_{round_index}_{call_index}",
            "function": {
                "name": function_name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        })
    return calls, None


def parse_harmony_tool_calls(content: str, round_index: int):
    """Recover GPT-OSS Harmony calls left in ``content`` by some servers."""
    text = content or ""
    marker_present = "to=functions." in text and "<|call|>" in text
    if not marker_present:
        return [], None
    matches = list(HARMONY_TOOL_CALL_RE.finditer(text))
    if not matches:
        return [], "malformed GPT-OSS Harmony tool call"
    trailing = text[matches[-1].end():].replace("<|end|>", "").strip()
    if trailing:
        return [], "unexpected text after GPT-OSS Harmony tool call"

    calls = []
    for call_index, match in enumerate(matches):
        function_name, raw_arguments = match.groups()
        try:
            arguments = json5.loads(raw_arguments.strip())
        except Exception:
            return [], f"Harmony call {call_index + 1} has invalid JSON arguments"
        if not isinstance(arguments, dict):
            return [], f"Harmony call {call_index + 1} arguments must be an object"
        calls.append({
            "type": "function",
            "id": f"harmony_tool_call_{round_index}_{call_index}",
            "function": {
                "name": function_name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        })
    return calls, None


def extract_harmony_reasoning(content: str) -> str:
    """Extract analysis text when GPT-OSS embeds it in Harmony ``content``."""
    return "\n\n".join(
        block.strip() for block in HARMONY_ANALYSIS_RE.findall(content or "")
        if block.strip()
    )


def extract_harmony_final(content: str) -> str:
    """Extract final text and remove GPT-OSS Harmony control tokens."""
    return "\n\n".join(
        block.strip() for block in HARMONY_FINAL_RE.findall(content or "")
        if block.strip()
    )


class MultiTurnReactAgent(FnCallAgent):
    def __init__(self,
                 function_list: Optional[List[Union[str, Dict, BaseTool]]] = None,
                 llm: Optional[Union[Dict, BaseChatModel]] = None,
                 **kwargs):
        if os.path.exists(llm["model_path"]):
            self.tokenizer = AutoTokenizer.from_pretrained(llm["model_path"])
        else:
            self.tokenizer = None
            print(f"Warning: Model path '{llm['model_path']}' not found locally. Token counting disabled.")
        self.llm_generate_cfg = llm["generate_cfg"]
        self.llm_local_path = llm["model_path"]
        self.max_context_tokens = int(llm.get("max_context_tokens", 128 * 1024))
        if self.max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        self.context_encoding = str(
            llm.get("context_encoding", "hf_chat_template")
        ).strip()
        self.context_count_fail_closed = bool(
            llm.get("context_count_fail_closed", False)
        )
        self._context_encode_messages = None
        if self.context_encoding == "deepseek_v4":
            module_path = os.fspath(llm.get("context_encoding_module") or "")
            if not module_path or not os.path.isfile(module_path):
                raise ValueError(
                    "deepseek_v4 context counting requires a readable "
                    f"context_encoding_module, got {module_path!r}"
                )
            spec = importlib.util.spec_from_file_location(
                "_agents_a1_deepseek_v4_encoding", module_path
            )
            if spec is None or spec.loader is None:
                raise ValueError(
                    f"cannot load DeepSeek-V4 context encoder from {module_path}"
                )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._context_encode_messages = module.encode_messages
        elif self.context_encoding != "hf_chat_template":
            raise ValueError(f"unsupported context_encoding: {self.context_encoding}")

        print(f"llm_generate_cfg: {self.llm_generate_cfg}")
        print(f"llm_local_path: {self.llm_local_path}")
        print(f"context_encoding: {self.context_encoding}")

    def call_server(self, msgs, planning_port, max_tries=10):
        # A runner may bind one agent instance to a specific endpoint.  When
        # unset, preserve the canonical environment/port behavior exactly.
        openai_api_key = getattr(self, "api_key", None) or os.getenv("AGENT_API_KEY", "EMPTY")
        openai_api_base = getattr(self, "api_base_url", None) or os.getenv(
            "AGENT_API_BASE_URL", f"http://127.0.0.1:{planning_port}/v1"
        )

        client = OpenAI(
            api_key=openai_api_key,
            base_url=openai_api_base,
            timeout=600.0,
        )

        base_sleep_time = 1
        extra_body = {}
        top_k = self.llm_generate_cfg.get("top_k", -1)
        if top_k != -1:
            extra_body["top_k"] = top_k
        for attempt in range(max_tries):
            try:
                print(f"--- Attempting to call the service, try {attempt + 1}/{max_tries} ---")
                chat_response = client.chat.completions.create(
                    model=self.model,
                    messages=msgs,
                    temperature=self.llm_generate_cfg.get('temperature', 0.6),
                    top_p=self.llm_generate_cfg.get('top_p', 0.95),
                    presence_penalty=self.llm_generate_cfg.get('presence_penalty', 1.1),
                    tools=TOOLS,
                    extra_body=extra_body or None,
                )
                return chat_response.choices[0].message

            except (APIError, APIConnectionError, APITimeoutError) as e:
                err = runtime_multimodal_error(
                    msgs,
                    model_path=self.llm_local_path,
                    served_model_name=self.model,
                    error_text=str(e),
                    base_url=openai_api_base,
                )
                if err:
                    raise RuntimeError(err) from e
                print(f"Error: Attempt {attempt + 1} failed with an API or network error: {e}")
            except Exception as e:
                print(f"Error: Attempt {attempt + 1} failed with an unexpected error: {e}")

            if attempt < max_tries - 1:
                sleep_time = base_sleep_time * (2 ** attempt) + random.uniform(0, 1)
                sleep_time = min(sleep_time, 30)
                print(f"Retrying in {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)
            else:
                print("Error: All retry attempts have been exhausted. The call has failed.")

        return "vllm server error!!!"

    def count_tokens(self, messages):
        if self.tokenizer is None:
            if self.context_count_fail_closed:
                raise RuntimeError("context token counting requires a local tokenizer")
            return 0
        try:
            flat = copy.deepcopy(flatten_messages_for_tokenization(messages))
            if self.context_encoding == "deepseek_v4":
                encoded_messages = flat
                if not encoded_messages:
                    raise ValueError("cannot count an empty message list")
                if encoded_messages[0].get("role") != "system":
                    encoded_messages.insert(0, {"role": "system", "content": ""})
                # Match SGLang serving_chat: OpenAI request tools are attached
                # to the leading system message before encoding_dsv4 renders
                # the DSML prompt.  Its default thinking mode is enabled for
                # this DeepSeek-V4 endpoint.
                encoded_messages[0]["tools"] = copy.deepcopy(TOOLS)
                full_prompt = self._context_encode_messages(
                    encoded_messages,
                    thinking_mode="thinking",
                )
                return len(self.tokenizer.encode(full_prompt))
            # Mirror SGLang's OpenAI chat preprocessing: tool-call arguments
            # arrive here as JSON strings but chat templates expect mappings.
            for message in flat:
                for tool_call in message.get("tool_calls") or []:
                    arguments = tool_call.get("function", {}).get("arguments")
                    if isinstance(arguments, str):
                        tool_call["function"]["arguments"] = json.loads(arguments)
            return len(self.tokenizer.apply_chat_template(
                flat,
                tokenize=True,
                add_generation_prompt=True,
                tools=TOOLS,
                return_dict=False,
            ))
        except Exception as exc:
            if self.context_count_fail_closed:
                raise RuntimeError(
                    f"{self.context_encoding} context token counting failed"
                ) from exc
            return 0

    def _run(self, data: str, model: str, **kwargs) -> List[List[Message]]:
        self.model = model
        try:
            question = data['item']['question']
        except:
            raw_msg = data['item']['messages'][1]["content"]
            question = raw_msg.split("User:")[1].strip() if "User:" in raw_msg else raw_msg

        start_time = time.time()
        planning_port = data['planning_port']
        answer = data['item']['answer']
        self.user_prompt = question
        system_prompt = SYSTEM_PROMPT + today_date()

        round = 0
        user_message = build_user_message(
            data["item"],
            question,
            model_path=self.llm_local_path,
            served_model_name=self.model,
            base_dir=data.get("base_dir"),
        )
        messages = [{"role": "system", "content": system_prompt}, user_message]
        passin_messages = copy.deepcopy(messages)
        num_llm_calls_available = MAX_LLM_CALL_PER_RUN

        while num_llm_calls_available > 0:
            if time.time() - start_time > 150 * 60:  # 150 minutes timeout
                return {
                    "question": question,
                    "answer": answer,
                    "messages": messages,
                    "prediction": 'No answer found after 2h30mins',
                    "termination": 'timeout'
                }

            round += 1
            num_llm_calls_available -= 1
            response = self.call_server(passin_messages, planning_port)
            print(response)
            reasoning_field, reasoning = _extract_reasoning(response)
            content = response.content
            native_tool_calls = response.tool_calls
            serialized_tool_calls = _serialize_native_tool_calls(native_tool_calls)
            malformed_text_tool_call = None
            raw_harmony_content = None
            if not serialized_tool_calls:
                harmony_marker_present = (
                    "to=functions." in (content or "") and "<|call|>" in (content or "")
                )
                serialized_tool_calls, malformed_text_tool_call = parse_harmony_tool_calls(
                    content or "", round
                )
                if serialized_tool_calls:
                    # GPT-OSS rejects Harmony channel tags when they are
                    # replayed in assistant content. The parsed function call
                    # below preserves the model action exactly.
                    if not reasoning:
                        reasoning = extract_harmony_reasoning(content or "")
                        reasoning_field = "reasoning"
                    raw_harmony_content = content
                    content = None
                elif harmony_marker_present and malformed_text_tool_call is not None:
                    # Keep malformed raw output for trajectory diagnosis, but
                    # never replay Harmony control tokens into the next API
                    # request. The existing feedback branch asks the model to
                    # issue a corrected call without adding a retry.
                    if not reasoning:
                        reasoning = extract_harmony_reasoning(content or "")
                        reasoning_field = "reasoning"
                    raw_harmony_content = content
                    content = ""
                elif malformed_text_tool_call is None:
                    serialized_tool_calls, malformed_text_tool_call = parse_text_tool_calls(
                        content or "", round
                    )
            if (
                not serialized_tool_calls
                and malformed_text_tool_call is None
                and "<|channel|>" in (content or "")
            ):
                # Some GPT-OSS servers leak non-tool Harmony wrappers into
                # ``content``. Normalize them before both answer detection and
                # replay; otherwise the chat template rejects its own tokens.
                raw_harmony_content = content
                if not reasoning:
                    reasoning = extract_harmony_reasoning(content or "")
                    reasoning_field = "reasoning"
                content = extract_harmony_final(content or "")
            print(
                f"Round {round}\n{reasoning=}\n{content=}\n"
                f"native_tool_calls={native_tool_calls}\n"
                f"fallback_tool_calls={serialized_tool_calls if not native_tool_calls else []}"
            )

            msg_entry = {
                "role": "assistant",
                reasoning_field: reasoning,
            }
            if serialized_tool_calls:
                if content is not None:
                    msg_entry["content"] = content
                msg_entry["tool_calls"] = serialized_tool_calls
            else:
                msg_entry["content"] = content or ""
            if raw_harmony_content is not None:
                msg_entry["raw_harmony_content"] = raw_harmony_content
            messages.append(msg_entry)
            passin_entry = copy.deepcopy(msg_entry)
            passin_entry.pop("raw_harmony_content", None)
            passin_messages.append(passin_entry)

            if serialized_tool_calls:
                for tool in serialized_tool_calls:
                    try:
                        tool_name = tool["function"]["name"]
                        tool_args = json5.loads(tool["function"]["arguments"])
                        tool_response = self.custom_call_tool(tool_name, tool_args)
                    except Exception as e:
                        tool_response = 'Error: ' + str(e)
                    tool_msg = {"role": "tool", "tool_call_id": tool["id"], "name": tool_name, "content": tool_response}
                    messages.append(tool_msg)
                    passin_messages.append(copy.deepcopy(tool_msg))
            elif malformed_text_tool_call is not None:
                malformed_msg = {
                    "role": "user",
                    "content": (
                        f"tool call malformed: {malformed_text_tool_call}. "
                        "Return complete <tool_call><function=name><parameter=key>value"
                        "</parameter></function></tool_call> markup, or provide the final "
                        "answer in <answer></answer> tags."
                    ),
                }
                messages.append(malformed_msg)
                passin_messages.append(copy.deepcopy(malformed_msg))
            else:
                if content is not None and '<answer>' in content and '</answer>' in content:
                    termination = 'answer'
                    break

                if content is not None and num_llm_calls_available <= 0 and '<answer>' not in content:
                    messages[-1]['content'] = 'Sorry, the number of llm calls exceeds the limit.'

            # Some legacy harness tests construct the agent via ``__new__`` and
            # intentionally bypass ``__init__``. Preserve their historical
            # 128K limit while allowing generation runners to set it explicitly.
            max_tokens = getattr(self, "max_context_tokens", 128 * 1024)
            token_count = self.count_tokens(passin_messages)
            print(f"round: {round}, token count: {token_count}")

            if token_count > max_tokens:
                print(f"Token quantity exceeds the limit: {token_count} > {max_tokens}")

                overflow_msg = "You have now reached the maximum context length you can handle. You should stop making tool calls and, based on all the information above, think again and provide what you consider the most likely answer in the following format:<think>your final thinking</think>\n<answer>your answer</answer>"
                messages[-1]['content'] = overflow_msg
                passin_messages[-1]['content'] = overflow_msg
                choice = self.call_server(passin_messages, planning_port)
                reasoning_field, reasoning = _extract_reasoning(choice)
                content = choice.content or ""
                tool_calls = choice.tool_calls
                serialized_overflow_tool_calls = _serialize_native_tool_calls(tool_calls)

                overflow_entry = {
                    "role": "assistant",
                    reasoning_field: reasoning,
                    "content": content.strip(),
                    "tool_calls": serialized_overflow_tool_calls or None,
                }
                messages.append(overflow_entry)
                passin_messages.append(copy.deepcopy(overflow_entry))
                for tool in serialized_overflow_tool_calls:
                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tool["id"],
                        "name": tool["function"]["name"],
                        "content": (
                            "Error: tool calls are disabled after the maximum "
                            "context limit is reached."
                        ),
                    }
                    messages.append(tool_msg)
                    passin_messages.append(copy.deepcopy(tool_msg))

                extracted_answer = re.sub(regex_pattern, '', content)
                if '<answer>' in content and '</answer>' in content:
                    prediction = extracted_answer.split('<answer>')[-1].split('</answer>')[0]
                    termination = 'generate an answer as token limit reached'
                else:
                    prediction = passin_messages[-1]['content']
                    termination = 'format error: generate an answer as token limit reached'
                return {
                    "question": question,
                    "answer": answer,
                    "messages": messages,
                    "prediction": prediction,
                    "termination": termination
                }

        extracted_answer = messages[-1]['content'].strip()
        if '<answer>' in extracted_answer and '</answer>' in extracted_answer:
            prediction = extracted_answer.split('<answer>')[-1].split('</answer>')[0]
            termination = 'answer'
        else:
            prediction = 'No answer found.'
            termination = 'answer not found'
            if num_llm_calls_available == 0:
                termination = 'exceed available llm calls'

        return {
            "question": question,
            "answer": answer,
            "messages": messages,
            "prediction": prediction,
            "termination": termination
        }

    def custom_call_tool(self, tool_name: str, tool_args: dict, **kwargs):
        if tool_name not in TOOL_MAP:
            return f"Error: Tool {tool_name} not found"
        # PythonInterpreter.call() takes the raw code string, not the args dict.
        if "python" in tool_name.lower():
            return TOOL_MAP[tool_name].call(tool_args["code"])
        tool_args["params"] = tool_args
        return TOOL_MAP[tool_name].call(tool_args, **kwargs)
