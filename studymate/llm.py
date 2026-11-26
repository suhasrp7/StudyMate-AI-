from __future__ import annotations

import os
from typing import List, Dict

import requests


class LLMClient:
    def __init__(self, provider: str = "huggingface") -> None:
        self.provider = provider.strip().lower()
        if self.provider not in {"huggingface", "watsonx", "transformers"}:
            raise ValueError("provider must be 'huggingface', 'watsonx', or 'transformers'")
        self._tf_pipeline = None

    def _build_prompt(self, question: str, contexts: List[Dict]) -> str:
        context_texts = []
        for c in contexts:
            src = c.get("source")
            page = c.get("page")
            txt = c.get("text", "")
            context_texts.append(f"[Source: {src}, Page: {page}]\n{txt}")
        context_block = "\n\n".join(context_texts)
        system = (
            "You are StudyMate, an academic assistant. Answer the user's question using only the provided context. "
            "Cite the sources with [Source: name, Page: n] where relevant. If the answer isn't in the context, say you don't know."
        )
        prompt = (
            f"<s>[SYSTEM]\n{system}\n\n"
            f"[CONTEXT]\n{context_block}\n\n"
            f"[QUESTION]\n{question}\n\n[ANSWER]"
        )
        return prompt

    def answer(self, question: str, contexts: List[Dict], max_new_tokens: int = 512) -> str:
        if self.provider == "transformers":
            return self._answer_transformers(question, contexts, max_new_tokens)
        prompt = self._build_prompt(question, contexts)
        if self.provider == "huggingface":
            return self._answer_hf(prompt, max_new_tokens)
        else:
            return self._answer_watsonx(prompt, max_new_tokens)

    def _answer_transformers(self, question: str, contexts: List[Dict], max_new_tokens: int) -> str:
        try:
            from transformers import pipeline
        except Exception as e:
            return f"Transformers not available: {e}"

        model_id = os.getenv("TRANSFORMERS_MODEL_ID", "ibm-granite/granite-3.1-2b-instruct")
        trust_remote_code_env = os.getenv("TRANSFORMERS_TRUST_REMOTE_CODE", "0").strip().lower()
        trust_remote_code = trust_remote_code_env in {"1", "true", "yes"}
        if self._tf_pipeline is None:
            try:
                self._tf_pipeline = pipeline("text-generation", model=model_id, trust_remote_code=trust_remote_code)
            except Exception as e:
                return f"Failed to initialize transformers pipeline: {e}"

        context_texts = []
        for c in contexts:
            src = c.get("source")
            page = c.get("page")
            txt = c.get("text", "")
            context_texts.append(f"[Source: {src}, Page: {page}]\n{txt}")
        context_block = "\n\n".join(context_texts)
        user_prompt = (
            "Answer the question strictly using the provided context. Cite sources in brackets like [Source: name, Page: n].\n\n"
            f"Context:\n{context_block}\n\nQuestion: {question}\nAnswer:"
        )
        messages = [
            {"role": "user", "content": user_prompt},
        ]
        try:
            out = self._tf_pipeline(
                messages,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
            )
            if isinstance(out, list) and out:
                item = out[0]
                if isinstance(item, dict):
                    gen = item.get("generated_text")
                    if isinstance(gen, list):
                        for turn in gen:
                            if isinstance(turn, dict) and turn.get("role") == "assistant":
                                return str(turn.get("content", "")).strip()
                        return str(gen)
                    if isinstance(gen, str):
                        return gen.strip()
                return str(item)
            return str(out)
        except Exception as e:
            return f"Transformers generation error: {e}"

    def _answer_hf(self, prompt: str, max_new_tokens: int) -> str:
        api_token = os.getenv("HF_API_TOKEN")
        model_id = os.getenv("HF_MODEL_ID", "mistralai/Mixtral-8x7B-Instruct-v0.1")
        if not api_token:
            return "Hugging Face API token not configured. Set HF_API_TOKEN in .env."
        url = f"https://api-inference.huggingface.co/models/{model_id}"
        headers = {"Authorization": f"Bearer {api_token}"}
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_new_tokens,
                "temperature": 0.3,
                "return_full_text": False,
            }
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and len(data) > 0 and "generated_text" in data[0]:
                return data[0]["generated_text"].strip()
            if isinstance(data, dict) and "generated_text" in data:
                return data["generated_text"].strip()
            return str(data)
        except Exception as e:
            return f"HF API error: {e}"

    def _answer_watsonx(self, prompt: str, max_new_tokens: int) -> str:
        try:
            from ibm_watsonx_ai.foundation_models import Model
            from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
            from ibm_watsonx_ai import Credentials
        except Exception:
            return "watsonx client not installed. Install ibm-watsonx-ai or switch PROVIDER."

        url = os.getenv("WATSONX_URL")
        api_key = os.getenv("WATSONX_API_KEY")
        project_id = os.getenv("WATSONX_PROJECT_ID")
        model_id = os.getenv("WATSONX_MODEL_ID", "mistralai/mixtral-8x7b-instruct-v01")
        if not (url and api_key and project_id):
            return "watsonx credentials not configured. Set WATSONX_URL, WATSONX_API_KEY, WATSONX_PROJECT_ID in .env."

        params = {
            GenParams.MAX_NEW_TOKENS: max_new_tokens,
            GenParams.TEMPERATURE: 0.3,
        }
        try:
            credentials = Credentials(url=url, api_key=api_key)
            model = Model(model_id=model_id, credentials=credentials, project_id=project_id, params=params)
            result = model.generate_text(prompt=prompt)
            if isinstance(result, dict):
                if "results" in result and result["results"]:
                    return result["results"][0].get("generated_text", "").strip()
                return str(result)
            return str(result)
        except Exception as e:
            return f"watsonx API error: {e}"
