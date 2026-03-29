"""
LLM Wrapper
-----------
Loads a quantized HuggingFace model (Mistral, Llama, etc.) locally.
4-bit quantization via bitsandbytes — fits 7-8B models in 8GB VRAM.

Model is swappable via config.yaml — no code changes needed.
"""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline,
)
from typing import List, Dict


SYSTEM_PROMPT = """You are a research assistant that answers questions about scientific papers.
Answer only based on the provided context. If the context does not contain enough information
to answer the question, say so clearly. Do not make up facts.
Always cite which paper or source your answer is based on."""


def build_prompt(query: str, context_chunks: list, history: List[Dict]) -> str:
    """
    Assemble the full prompt with conversation history + retrieved context.

    Args:
        query:          current user question
        context_chunks: list of (Document, score) from retrieval
        history:        list of {'role': ..., 'content': ...} dicts
    """
    # Format retrieved context
    context_str = ""
    for i, (chunk, score) in enumerate(context_chunks):
        source = chunk.title if chunk.title else chunk.source
        context_str += f"\n[{i+1}] Source: {source}"
        if chunk.page:
            context_str += f", Page {chunk.page}"
        context_str += f"\n{chunk.text}\n"

    # Format conversation history
    history_str = ""
    for turn in history[-6:]:   # keep last 3 exchanges
        role    = "User" if turn['role'] == 'user' else "Assistant"
        history_str += f"{role}: {turn['content']}\n"

    prompt = f"""{SYSTEM_PROMPT}

--- Retrieved Context ---
{context_str}
--- End Context ---

{history_str}User: {query}
Assistant:"""

    return prompt


class LLM:
    def __init__(self, config: dict):
        llm_cfg    = config['llm']
        model_name = llm_cfg['model_name']
        device     = llm_cfg.get('device', 'cuda')

        print(f"Loading LLM: {model_name}")
        print(f"  4-bit quantization: {llm_cfg['load_in_4bit']}")

        self.max_new_tokens = llm_cfg['max_new_tokens']
        self.temperature    = llm_cfg['temperature']

        # Quantization config
        if llm_cfg['load_in_4bit'] and device == 'cuda':
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=torch.float16
            )
            model_kwargs = {'quantization_config': bnb_config,
                            'device_map': 'auto'}
        else:
            # CPU fallback — no quantization
            print("  [info] Running on CPU — this will be slow")
            model_kwargs = {'torch_dtype': torch.float32,
                            'device_map': 'cpu'}

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model     = AutoModelForCausalLM.from_pretrained(
            model_name, **model_kwargs
        )

        self.pipe = pipeline(
            'text-generation',
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
            repetition_penalty=1.1,
        )
        print("LLM ready.")

    def generate(self, prompt: str) -> str:
        """Generate a response given an assembled prompt string."""
        output = self.pipe(prompt)[0]['generated_text']

        # Strip the prompt from the output — return only new tokens
        if output.startswith(prompt):
            output = output[len(prompt):]

        return output.strip()
